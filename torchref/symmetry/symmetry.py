"""Symmetry groups and everything derivable from their operations alone.

:class:`Symmetry` holds a group as rotation matrices and fractional translations and
derives what needs nothing else: expansion of positions and Miller indices,
translation phases, the reflection predicates (centric, systematically absent,
multiplicity), symmetry-compatible grid sizes, and real-space map symmetrization.
Nothing here knows about crystals, so a group assembled from a raw operation list
serves non-crystallographic symmetry equally well.
:class:`~torchref.symmetry.spacegroup.SpaceGroup` specialises it with the
crystallographic identity and the CCP4 asymmetric-unit conventions.

Rotation composes; translation does not. Translation acts *additively* on real-space
positions and as a *phase* ``exp(2 pi i h.t)`` in reciprocal space, so the two are
separate primitives rather than one method behind a flag. And ``h' = R^T h`` is not a
third law: it is :meth:`Symmetry.apply_rotations` on :attr:`Symmetry.reciprocal`, the
same group carrying the transposed rotations. Routing every caller through those
primitives is what keeps the real/reciprocal transpose from being re-decided, and got
wrong, at each site.

Every expansion returns operations on the *leading* axis -- ``(n_ops, ...)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from typing import TYPE_CHECKING

import numpy as np
import torch

from torchref.config import get_float_dtype, get_int_dtype
from torchref.utils.device_mixin import DeviceMixin

if TYPE_CHECKING:
    from torchref.symmetry.cell import Cell

# Fractional translations are exact multiples of 1/24 (the denominator gemmi stores
# them over), which is what lets :meth:`Symmetry.grid_requirements` recover exact
# denominators instead of guessing at a float tolerance.
_TRANSLATION_DENOMINATOR = 24

# Tolerance for equality modulo 1 in the float64 derivations below (centring vectors,
# origin shifts, duplicate rotations).
_PHASE_TOL = 1e-6

# Tolerance for "h.t is an integer" in :meth:`Symmetry.is_absent`. Translations are
# k/24, so h.t is integral or off by at least 1/24. In float32 it is only good to about
# |h| * 1e-7, because 1/3 and 2/3 are inexact: past 1e-6 already at |h| ~ 15.
_ABSENCE_TOL = 1e-2


@dataclass(frozen=True)
class OriginShifts:
    """Translational part of a space group's Euclidean normalizer, modulo the lattice.

    Every shift ``t = discrete[i] + sum_j alpha_j * continuous[j]`` leaves the
    space group invariant (``(I - R) t`` lies in ``Z^3 + centring`` for every
    operation ``R``), so shifting a crystal structure by ``t`` only multiplies
    each structure factor ``F(h)`` by a phase ``exp(2 pi i h.t)`` and leaves
    all reflection amplitudes unchanged.

    Attributes
    ----------
    discrete : torch.Tensor
        Fractional coset representatives of shape ``(n_discrete, 3)`` modulo
        lattice, centring translations, and continuous polar shifts; the first
        row is always ``(0, 0, 0)``.
    continuous : torch.Tensor
        Unit fractional basis vectors of shape ``(n_continuous, 3)`` spanning
        the free (polar) origin-shift subspace, where ``n_continuous`` is 0
        (fixed origin, e.g. ``P 21 21 21``), 1 (polar axis, e.g. ``P 21``),
        2 (mirror plane, e.g. ``P m``), or 3 (``P 1``).
    """

    discrete: torch.Tensor
    continuous: torch.Tensor


def _rref_float64(matrix: np.ndarray, tol: float = 1e-7) -> tuple[np.ndarray, list[int]]:
    """Reduced row echelon form of a small float64 matrix, returning ``(basis, pivots)``."""
    m = matrix.astype(np.float64, copy=True)
    rows, cols = m.shape
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        piv = r + int(np.argmax(np.abs(m[r:, c])))
        if abs(m[piv, c]) < tol:
            continue
        m[[r, piv]] = m[[piv, r]]
        m[r] = m[r] / m[r, c]
        for i in range(rows):
            if i != r:
                m[i] -= m[i, c] * m[r]
        pivots.append(c)
        r += 1
    return m[: len(pivots)], pivots


def is_fft_friendly(n: int) -> bool:
    """Whether ``n`` factors into 2, 3 and 5 only, as radix-2,3,5 FFTs want.

    Parameters
    ----------
    n : int
        Candidate grid length.

    Returns
    -------
    bool
        True for 128 and 135, False for 131 and for any ``n <= 0``.
    """
    if n <= 0:
        return False

    for factor in (2, 3, 5):
        while n % factor == 0:
            n //= factor

    return n == 1


def find_fft_friendly_size(n: int, divisibility: int = 1) -> int:
    """Smallest FFT-friendly size at or above ``n`` that ``divisibility`` divides.

    Parameters
    ----------
    n : int
        Minimum grid length.
    divisibility : int, default 1
        Required divisor, e.g. 2 for a screw axis.

    Returns
    -------
    int
        131 gives 135; 131 at divisibility 2 gives 144.
    """
    candidate = n
    if candidate % divisibility != 0:
        candidate = ((candidate // divisibility) + 1) * divisibility

    while not is_fft_friendly(candidate):
        candidate += divisibility

    return candidate


@dataclass(eq=False, repr=False)
class Symmetry(DeviceMixin):
    """A symmetry group as operations, plus everything they imply.

    Mutable by design; prefer :meth:`copy` over editing in place. Derived quantities
    live in one cache that :meth:`reset_cache` clears -- and that ``.to()`` clears for
    you, since :class:`~torchref.utils.device_mixin.DeviceMixin` invalidates caches on
    every move.

    Parameters
    ----------
    matrices : torch.Tensor
        Rotation matrices, shape ``(n_ops, 3, 3)``, in the fractional basis.
    translations : torch.Tensor
        Fractional translations, shape ``(n_ops, 3)``. Coerced onto ``matrices``'
        device and dtype, so the two can never end up split.

    Attributes
    ----------
    matrices, translations : torch.Tensor
        The operations, as above.

    Notes
    -----
    Holds no refinable parameters -- symmetry operations are fixed constants -- so it
    is a plain dataclass rather than an ``nn.Module``, and there is no gradient path
    through it.

    Writing into :attr:`matrices` or :attr:`translations` in place does **not**
    invalidate the cache, so the reciprocal stack and any built operator would keep
    answering for the old operations. Nothing here mutates them, and :meth:`copy` is
    the intended way to vary a group; if you must edit in place, call
    :meth:`reset_cache` afterwards.
    """

    matrices: torch.Tensor
    translations: torch.Tensor
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Validate the operation shapes and put both tensors on one device/dtype."""
        if self.matrices.ndim != 3 or self.matrices.shape[-2:] != (3, 3):
            raise ValueError(
                f"matrices must have shape (n_ops, 3, 3), got "
                f"{tuple(self.matrices.shape)}"
            )
        if self.translations.ndim != 2 or self.translations.shape[-1] != 3:
            raise ValueError(
                f"translations must have shape (n_ops, 3), got "
                f"{tuple(self.translations.shape)}"
            )
        if self.translations.shape[0] != self.matrices.shape[0]:
            raise ValueError(
                f"matrices and translations disagree on n_ops: "
                f"{self.matrices.shape[0]} vs {self.translations.shape[0]}"
            )

        # One device and dtype for the pair. A split here would surface much later, as
        # a device mismatch inside whichever expansion happened to touch both.
        self.translations = self.translations.to(
            device=self.matrices.device, dtype=self.matrices.dtype
        )

    # =========================================================================
    # Identity
    # =========================================================================

    @property
    def n_ops(self) -> int:
        """Number of symmetry operations."""
        return int(self.matrices.shape[0])

    @property
    def device(self) -> torch.device:
        """Device the operations live on."""
        return self.matrices.device

    @property
    def dtype(self) -> torch.dtype:
        """Floating dtype of the operations."""
        return self.matrices.dtype

    # =========================================================================
    # The primitives
    # =========================================================================

    @property
    def reciprocal(self) -> "Symmetry":
        """The same group carrying the transposed rotations, for reciprocal space.

        ``h' = R^T h``, so Miller-index expansion is :meth:`apply_rotations` on this
        object rather than a law of its own. Cached.

        Returns
        -------
        Symmetry
            Group with ``matrices = R^T`` and this group's translations.

        Notes
        -----
        The translations come along because :meth:`phase_factors` needs them, but in
        reciprocal space a translation is a *phase*, not a shift: calling
        :meth:`apply_translations` on this object is meaningless.
        """
        cached = self._cache.get("reciprocal")
        if cached is None:
            cached = Symmetry(
                matrices=self.matrices.transpose(-2, -1).contiguous(),
                translations=self.translations,
            )
            self._cache["reciprocal"] = cached
        return cached

    def apply_rotations(self, v: torch.Tensor) -> torch.Tensor:
        """Rotate ``v`` by every operation: ``R v``.

        The one batched matmul behind every expansion. Translation is not applied --
        compose with :meth:`apply_translations` for real-space positions, or use
        :attr:`reciprocal` for Miller indices.

        Parameters
        ----------
        v : torch.Tensor
            Vectors of shape ``(N, 3)``, in the fractional basis.

        Returns
        -------
        torch.Tensor
            Shape ``(n_ops, N, 3)``, rotated by each operation in turn.
        """
        v = v.to(device=self.device, dtype=self.dtype)
        # result[o, n, i] = sum_j matrices[o, i, j] * v[n, j]
        return torch.einsum("oij,nj->oni", self.matrices, v)

    def apply_translations(self, v: torch.Tensor) -> torch.Tensor:
        """Add each operation's fractional translation: ``v + t``.

        Real space only; in reciprocal space a translation is a phase, see
        :meth:`phase_factors`.

        Parameters
        ----------
        v : torch.Tensor
            Shape ``(n_ops, N, 3)`` -- typically straight out of
            :meth:`apply_rotations` -- or ``(N, 3)`` to broadcast one set of vectors
            across all operations.

        Returns
        -------
        torch.Tensor
            Shape ``(n_ops, N, 3)``.
        """
        v = v.to(device=self.device, dtype=self.dtype)
        if v.ndim == 2:
            v = v.unsqueeze(0).expand(self.n_ops, -1, -1)
        elif v.shape[0] != self.n_ops:
            raise ValueError(
                f"expected a leading axis of n_ops={self.n_ops} or a bare (N, 3), "
                f"got {tuple(v.shape)}"
            )
        return v + self.translations.unsqueeze(1)

    def phase_factors(self, hkl: torch.Tensor) -> torch.Tensor:
        """Structure-factor phase shift per operation: ``exp(2 pi i h.t)``.

        The reciprocal-space action of a translation. Pairs with
        ``self.reciprocal.apply_rotations(hkl)`` to combine symmetry-equivalent
        structure factors.

        Parameters
        ----------
        hkl : torch.Tensor
            Miller indices, shape ``(N, 3)``, integer or float.

        Returns
        -------
        torch.Tensor
            Complex phase factors of shape ``(n_ops, N)``.

        Notes
        -----
        The phase stays at this group's floating dtype rather than being forced to
        float32, so a float64 configuration yields complex128 instead of silently
        narrowing to complex64.

        This is the *complex factor* form, ``exp(+2 pi i h.t)``, for combining
        structure factors. Expanding the *phases* of reflection data instead needs a
        signed offset in radians, ``-2 pi h.t``, which
        :meth:`~torchref.symmetry.spacegroup.SpaceGroup.expand_hkl` computes itself.
        The two are not interchangeable and the sign difference is invisible in
        P21/P212121/C2 -- see ``tests/unit/symmetry/test_phase_convention.py``.
        """
        hkl = hkl.to(device=self.device, dtype=self.dtype)
        h_dot_t = torch.matmul(hkl, self.translations.T).T  # (n_ops, N)
        return torch.exp(1j * (2.0 * math.pi * h_dot_t))

    # =========================================================================
    # Named expansions
    # =========================================================================

    def expand_positions(self, xyz_fractional: torch.Tensor) -> torch.Tensor:
        """Expand fractional positions by every operation: ``R x + t``.

        Fixes the composition order in one place -- ``R x + t``, not ``R (x + t)``.

        Parameters
        ----------
        xyz_fractional : torch.Tensor
            Fractional coordinates, shape ``(N, 3)``.

        Returns
        -------
        torch.Tensor
            Shape ``(n_ops, N, 3)``, unwrapped (values may fall outside ``[0, 1)``).
        """
        return self.apply_translations(self.apply_rotations(xyz_fractional))

    def expand_directions(self, v_fractional: torch.Tensor) -> torch.Tensor:
        """Expand fractional directions or displacements: ``R v``, no translation.

        Parameters
        ----------
        v_fractional : torch.Tensor
            Fractional vectors, shape ``(N, 3)``.

        Returns
        -------
        torch.Tensor
            Shape ``(n_ops, N, 3)``.
        """
        return self.apply_rotations(v_fractional)

    def expand_to_P1(self, xyz_fractional: torch.Tensor) -> torch.Tensor:
        """Flatten :meth:`expand_positions` into one P1 coordinate list.

        Parameters
        ----------
        xyz_fractional : torch.Tensor
            Fractional coordinates, shape ``(N, 3)``.

        Returns
        -------
        torch.Tensor
            Shape ``(n_ops * N, 3)``, operation-major.
        """
        return self.expand_positions(xyz_fractional).reshape(-1, 3)

    def expand_reciprocal(self, hkl: torch.Tensor) -> torch.Tensor:
        """Symmetry-equivalent Miller indices: ``h' = R^T h``.

        Parameters
        ----------
        hkl : torch.Tensor
            Miller indices, shape ``(N, 3)``.

        Returns
        -------
        torch.Tensor
            Shape ``(n_ops, N, 3)``, rounded to the configured int dtype. Rounding is
            exact for valid operations on integer indices and only mops up float error.
        """
        equivalents = self.reciprocal.apply_rotations(hkl)
        return torch.round(equivalents).to(get_int_dtype())

    # =========================================================================
    # Reflection predicates
    # =========================================================================

    def is_centric(self, hkl: torch.Tensor) -> torch.Tensor:
        """Whether each reflection is centric, i.e. some operation maps ``h -> -h``.

        A centric reflection has its phase restricted to 0 or pi.

        Parameters
        ----------
        hkl : torch.Tensor
            Miller indices, shape ``(..., 3)``.

        Returns
        -------
        torch.Tensor
            Boolean mask of shape ``(...)``, on ``hkl``'s device.
        """
        original_shape = hkl.shape[:-1]
        with torch.no_grad():
            flat = hkl.reshape(-1, 3)
            equivalents = self.expand_reciprocal(flat)  # (n_ops, N, 3)
            target = -flat.to(device=equivalents.device, dtype=get_int_dtype())
            centric = (equivalents == target).all(dim=-1).any(dim=0)
        return centric.reshape(original_shape).to(hkl.device)

    def is_absent(self, hkl: torch.Tensor) -> torch.Tensor:
        """Whether each reflection is systematically absent.

        Absent when some operation maps ``h -> h`` while ``h.t`` is non-integral: the
        reflection is destroyed by interference from that translation.

        Parameters
        ----------
        hkl : torch.Tensor
            Miller indices, shape ``(..., 3)``.

        Returns
        -------
        torch.Tensor
            Boolean mask of shape ``(...)``, on ``hkl``'s device.
        """
        original_shape = hkl.shape[:-1]
        with torch.no_grad():
            flat = hkl.reshape(-1, 3)
            equivalents = self.expand_reciprocal(flat)  # (n_ops, N, 3)
            target = flat.to(device=equivalents.device, dtype=get_int_dtype())
            maps_to_self = (equivalents == target).all(dim=-1)  # (n_ops, N)

            h_dot_t = torch.matmul(
                flat.to(device=self.device, dtype=self.dtype), self.translations.T
            ).T  # (n_ops, N)
            non_integral = (h_dot_t - torch.round(h_dot_t)).abs() > _ABSENCE_TOL

            absent = (maps_to_self & non_integral).any(dim=0)
        return absent.reshape(original_shape).to(hkl.device)

    def epsilon(self, hkl: torch.Tensor, *, friedel: bool = True) -> torch.Tensor:
        """Reflection multiplicity: operations mapping ``h`` to ``h``, or also to ``-h``.

        Parameters
        ----------
        hkl : torch.Tensor
            Miller indices, shape ``(N, 3)``.
        friedel : bool, default True
            Also count operations mapping ``h -> -h``, the convention sigma_A
            estimation is calibrated on. ``False`` gives the conventional
            crystallographic count, which molecular replacement and the Wilson
            statistics use. The two differ only on centric reflections.

        Returns
        -------
        torch.Tensor
            Multiplicities of shape ``(N,)`` at the configured float dtype, floored at
            1, on ``hkl``'s device. Both settings count lattice-centring cosets, so on
            a centred lattice every reflection carries the centring order as a factor
            (2 for general reflections in C2, where a primitive lattice gives 1).
        """
        float_dtype = get_float_dtype()
        with torch.no_grad():
            equivalents = self.expand_reciprocal(hkl)  # (n_ops, N, 3)
            target = hkl.to(device=equivalents.device, dtype=get_int_dtype())
            fixes = (equivalents == target).all(dim=-1)
            if friedel:
                fixes = fixes | (equivalents == -target).all(dim=-1)
            eps = fixes.sum(dim=0).clamp(min=1).to(float_dtype)
        return eps.to(hkl.device)

    # =========================================================================
    # Lattice centring, polar axes, origin shifts and Cartesian operators
    # =========================================================================

    def centring_vectors(self) -> torch.Tensor:
        """Fractional lattice-centring translations (identity-rotation ops), mod 1.

        Includes ``(0, 0, 0)``. Cached on the instance.

        Returns
        -------
        torch.Tensor
            Unique fractional translations of shape ``(n_centring, 3)`` in
            ``[0, 1)``, on this group's device and dtype. This is the cached
            tensor itself: clone it before writing into it.
        """
        cached = self._cache.get("centring_vectors")
        if cached is not None:
            return cached

        # Small 3x3 integer-derived arithmetic runs on CPU float64 for exact
        # rounding and MPS compatibility, then moves to this group's device/dtype.
        rot = self.matrices.detach().cpu().numpy().astype(np.float64)
        tran = self.translations.detach().cpu().numpy().astype(np.float64)
        ident = np.all(np.abs(rot - np.eye(3)) < _PHASE_TOL, axis=(1, 2))
        cen = np.mod(tran[ident], 1.0)
        cen[np.abs(cen - 1.0) < _PHASE_TOL] = 0.0
        cen[np.abs(cen) < _PHASE_TOL] = 0.0
        # Rounding only identifies duplicates; 1/3 keeps its full precision.
        _, first = np.unique(np.round(cen, 6), axis=0, return_index=True)
        uniq = cen[first] if len(cen) else np.zeros((1, 3), dtype=np.float64)
        result = torch.tensor(uniq, dtype=self.dtype, device=self.device)
        self._cache["centring_vectors"] = result
        return result

    def allowed_origin_shifts(self) -> OriginShifts:
        """Translational Euclidean normalizer modulo lattice and centring.

        Derives both the continuous polar subspace (solutions of
        ``(I - R) v = 0`` for all operations ``R``) and the discrete coset
        representatives (``(I - R) t in Z^3 + centring`` on the 1/24 grid,
        which covers every crystallographic space-group setting). Cached.

        Returns
        -------
        OriginShifts
            ``discrete`` of shape ``(n_discrete, 3)`` and ``continuous`` of
            shape ``(n_continuous, 3)`` in fractional coordinates, on this
            group's device and dtype. These are the cached tensors themselves:
            clone them before writing into them.
        """
        cached = self._cache.get("allowed_origin_shifts")
        if cached is not None:
            return cached

        rot = self.matrices.detach().cpu().numpy().astype(np.float64)
        ru = np.unique(np.round(rot, 6), axis=0)
        cen = self.centring_vectors().detach().cpu().numpy().astype(np.float64)

        eye = np.eye(3, dtype=np.float64)
        stacked = np.concatenate([eye - r for r in ru], axis=0)
        _, sv, vt = np.linalg.svd(stacked)
        null = vt[np.sum(sv > 1e-8) :]
        dim_cont = len(null)

        if dim_cont == 3:
            shifts = OriginShifts(
                discrete=torch.zeros((1, 3), dtype=self.dtype, device=self.device),
                continuous=torch.eye(3, dtype=self.dtype, device=self.device),
            )
            self._cache["allowed_origin_shifts"] = shifts
            return shifts

        if dim_cont > 0:
            basis, pivots = _rref_float64(null)
            # Snap rational entries from SVD noise when the basis is integral
            # (true for every crystallographic space group).
            if np.allclose(basis, np.round(basis), atol=1e-5):
                basis = np.round(basis)
            cont_np = basis / np.linalg.norm(basis, axis=-1, keepdims=True)
        else:
            basis = np.zeros((0, 3), dtype=np.float64)
            pivots = []
            cont_np = np.zeros((0, 3), dtype=np.float64)

        grid = np.arange(_TRANSLATION_DENOMINATOR, dtype=np.float64) / _TRANSLATION_DENOMINATOR
        axes = [([0.0] if axis in pivots else grid) for axis in range(3)]
        candidates = np.array(list(product(*axes)), dtype=np.float64)

        valid = np.ones(len(candidates), dtype=bool)
        for r in ru:
            img = candidates @ (eye - r).T  # (M, 3)
            diff = img[:, None, :] - cen[None, :, :]  # (M, C, 3)
            res = np.abs(diff - np.round(diff))
            valid &= np.any(np.all(res < _PHASE_TOL, axis=-1), axis=-1)

        reps: list[np.ndarray] = []
        for t in candidates[valid]:
            is_dup = False
            for u in reps:
                diff = (t - u)[None, :] - cen  # (C, 3)
                if dim_cont > 0:
                    diff = diff - diff[:, pivots] @ basis
                res = np.abs(diff - np.round(diff))
                if np.any(np.all(res < _PHASE_TOL, axis=-1)):
                    is_dup = True
                    break
            if not is_dup:
                reps.append(t)

        disc_np = np.array(reps, dtype=np.float64) if reps else np.zeros((1, 3), dtype=np.float64)
        shifts = OriginShifts(
            discrete=torch.tensor(disc_np, dtype=self.dtype, device=self.device),
            continuous=torch.tensor(cont_np, dtype=self.dtype, device=self.device),
        )
        self._cache["allowed_origin_shifts"] = shifts
        return shifts

    def polar_axes(self) -> torch.Tensor:
        """Unit fractional basis vectors of the continuous origin-shift subspace.

        Shorthand for ``self.allowed_origin_shifts().continuous``. Empty
        ``(0, 3)`` tensor for non-polar groups (e.g. ``P 21 21 21``),
        ``(1, 3)`` for polar groups (e.g. ``[[0, 1, 0]]`` for ``P 21``,
        ``[[1, 1, 1]] / sqrt(3)`` for ``R 3:R``), ``(2, 3)`` for mirror groups,
        and ``(3, 3)`` for ``P 1``.

        Returns
        -------
        torch.Tensor
            Fractional unit directions of shape ``(n_continuous, 3)``, on this
            group's device and dtype. This is the cached tensor itself: clone it
            before writing into it.
        """
        return self.allowed_origin_shifts().continuous

    def cartesian_rotations(
        self,
        cell: "Cell",
        *,
        unique: bool = True,
        proper_only: bool = False,
        orthogonality_tol: float = 2e-2,
    ) -> torch.Tensor:
        """Symmetry rotation matrices ``B R B^-1`` in Cartesian coordinates.

        Deposited unit cells are occasionally rounded enough that ``B R B^-1``
        departs from exact orthogonality by ~``1e-3``; the polar factor
        ``U V^T`` removes that rounding while refusing genuine cell/symmetry
        mismatches exceeding ``orthogonality_tol``.

        Parameters
        ----------
        cell : Cell
            Unit cell supplying the orthogonalization matrix ``B``.
        unique : bool, default True
            Deduplicate identical rotations (e.g. centring copies). ``False``
            returns one matrix per operation in operation order.
        proper_only : bool, default False
            Keep only proper rotations (``det(R) > 0``).
        orthogonality_tol : float, default 2e-2
            Maximum tolerated ``max|R R^T - I|`` before polar snapping.

        Returns
        -------
        torch.Tensor
            Cartesian rotation matrices of shape ``(G, 3, 3)``, on this group's
            device and dtype.

        Raises
        ------
        ValueError
            If any ``B R B^-1`` deviates from orthogonality by more than
            ``orthogonality_tol`` (indicating a cell/space-group mismatch).
        """
        B = cell.fractional_matrix.detach().cpu().numpy().astype(np.float64)
        B_inv = np.linalg.inv(B)
        M = self.matrices.detach().cpu().numpy().astype(np.float64)
        R = B @ M @ B_inv  # (n_ops, 3, 3)

        eye = np.eye(3, dtype=np.float64)
        err = float(np.max(np.abs(R @ np.swapaxes(R, -1, -2) - eye)))
        if err >= orthogonality_tol:
            raise ValueError(
                f"Symmetry operator is not orthogonal in the cell's Cartesian frame "
                f"(max |R R^T - I| = {err:.2e} >= {orthogonality_tol:.2e}); "
                f"check cell/space-group compatibility."
            )
        u, _, vh = np.linalg.svd(R)
        R = u @ vh

        if proper_only:
            R = R[np.linalg.det(R) > 0.0]

        if unique:
            dedup: list[np.ndarray] = []
            for r in R:
                if not any(np.max(np.abs(r - u_r)) < _PHASE_TOL for u_r in dedup):
                    dedup.append(r)
            R = np.stack(dedup, axis=0) if dedup else np.zeros((0, 3, 3), dtype=np.float64)

        return torch.tensor(R, dtype=self.dtype, device=self.device)

    # =========================================================================
    # Grid compatibility
    # =========================================================================

    def grid_requirements(self) -> dict:
        """Per-axis grid divisibility for interpolation-free symmetry expansion.

        Read off the denominators of the fractional translations, so a grid meeting
        them indexes every symmetry mate at an exact integer.

        Returns
        -------
        dict
            ``{'nx_mod': int, 'ny_mod': int, 'nz_mod': int}`` -- P21 gives
            ``(1, 2, 1)``, P212121 gives ``(2, 2, 2)``.
        """
        mods = [1, 1, 1]
        # Recover each denominator from the integer numerator over 1/24 rather than
        # from the float directly: 1/3 is not representable in float32, so
        # ``Fraction(float)`` would need a tolerance where this is exact.
        numerators = torch.round(
            self.translations.detach().cpu() * _TRANSLATION_DENOMINATOR
        ).to(get_int_dtype())

        for op_numerators in numerators.tolist():
            for axis, numerator in enumerate(op_numerators):
                if numerator % _TRANSLATION_DENOMINATOR == 0:
                    continue
                denominator = Fraction(
                    int(numerator), _TRANSLATION_DENOMINATOR
                ).denominator
                mods[axis] = math.lcm(mods[axis], denominator)

        return {"nx_mod": mods[0], "ny_mod": mods[1], "nz_mod": mods[2]}

    def check_grid_compatibility(self, grid_shape: tuple) -> dict:
        """Check a grid against this group's divisibility and against the FFT.

        Parameters
        ----------
        grid_shape : tuple of int
            Grid dimensions ``(nx, ny, nz)``.

        Returns
        -------
        dict
            ``compatible`` (both tests pass), ``symmetry_compatible``,
            ``fft_friendly``, ``can_use_direct_indexing`` (interpolation-free expansion
            possible; equal to ``symmetry_compatible``), ``issues`` (per-axis
            descriptions, empty when compatible) and ``requirements`` (from
            :meth:`grid_requirements`).
        """
        requirements = self.grid_requirements()
        issues = []

        for axis, name in enumerate(("nx", "ny", "nz")):
            modulus = requirements[f"{name}_mod"]
            length = int(grid_shape[axis])
            if length % modulus != 0:
                issues.append(
                    f"{name}={length} not divisible by {modulus} "
                    f"(required by the symmetry)"
                )

        symmetry_compatible = len(issues) == 0

        fft_friendly = True
        for axis, name in enumerate(("nx", "ny", "nz")):
            length = int(grid_shape[axis])
            if not is_fft_friendly(length):
                fft_friendly = False
                issues.append(
                    f"{name}={length} is not FFT-friendly (not a product of 2, 3, 5)"
                )

        return {
            "compatible": symmetry_compatible and fft_friendly,
            "symmetry_compatible": symmetry_compatible,
            "fft_friendly": fft_friendly,
            "can_use_direct_indexing": symmetry_compatible,
            "issues": issues,
            "requirements": requirements,
        }

    def can_index_directly(self, grid_shape: tuple) -> bool:
        """Whether ``grid_shape`` admits interpolation-free symmetry expansion.

        The question :meth:`symmetrize_map` answers internally when choosing an
        implementation, exposed so callers can ask it without building an operator.

        Parameters
        ----------
        grid_shape : tuple of int
            Grid dimensions ``(nx, ny, nz)``.

        Returns
        -------
        bool
            True when every symmetry mate lands on an exact grid point.
        """
        return bool(self.check_grid_compatibility(grid_shape)["symmetry_compatible"])

    def suggest_grid_size(
        self, min_grid_shape: tuple, make_fft_friendly: bool = True
    ) -> tuple:
        """Smallest grid at or above ``min_grid_shape`` meeting the divisibility.

        Parameters
        ----------
        min_grid_shape : tuple of int
            Minimum dimensions ``(nx, ny, nz)``.
        make_fft_friendly : bool, default True
            Also require factors of 2, 3 and 5 only.

        Returns
        -------
        tuple of int
            Suggested ``(nx, ny, nz)``.
        """
        requirements = self.grid_requirements()

        def next_valid(length: int, divisibility: int) -> int:
            if make_fft_friendly:
                return find_fft_friendly_size(length, divisibility)
            if length % divisibility == 0:
                return length
            return ((length // divisibility) + 1) * divisibility

        return tuple(
            next_valid(int(min_grid_shape[axis]), requirements[f"{name}_mod"])
            for axis, name in enumerate(("nx", "ny", "nz"))
        )

    def optimal_grid_size(
        self, cell: "Cell", max_res: float, make_fft_friendly: bool = True
    ) -> tuple:
        """Smallest grid that samples ``cell`` to ``max_res`` and suits this group.

        Composes the cell's Shannon-Nyquist minimum with
        :meth:`suggest_grid_size`; the oversampling factor is the cell's, so every
        grid-sizing path shares one setting.

        Parameters
        ----------
        cell : Cell
            Unit cell.
        max_res : float
            Maximum resolution in Angstroms.
        make_fft_friendly : bool, default True
            Also require factors of 2, 3 and 5 only.

        Returns
        -------
        tuple of int
            Grid dimensions ``(nx, ny, nz)``.
        """
        return self.suggest_grid_size(
            cell.compute_grid_size(max_res), make_fft_friendly=make_fft_friendly
        )

    # =========================================================================
    # Real-space maps
    # =========================================================================

    def map_operator(self, map_shape):
        """Cached operator that applies this group to maps of ``map_shape``.

        Two implementations: exact integer indexing when the grid permits it, and
        ``grid_sample`` interpolation otherwise. Which one you get depends on the grid,
        so a mis-sized grid costs accuracy -- :meth:`can_index_directly` reports the
        distinction, and :meth:`suggest_grid_size` fixes it.

        Parameters
        ----------
        map_shape : tuple of int
            Density map dimensions ``(nx, ny, nz)``.

        Returns
        -------
        _MapSymmetryDirect or _MapSymmetryInterpolation
            The operator, memoized for the most recent shape only.

        Notes
        -----
        Only the last shape is kept. The interpolating operator holds sampling grids of
        shape ``(n_ops, nx, ny, nz, 3)`` -- hundreds of megabytes at production grid
        sizes -- so a dictionary keyed on shape would quietly make this object
        expensive to hold and to move between devices.
        """
        from torchref.symmetry.map_symmetry import build_map_operator

        key = tuple(int(n) for n in map_shape)
        cached = self._cache.get("map_operator")
        if cached is not None and cached[0] == key:
            return cached[1]

        operator = build_map_operator(self, key)
        self._cache["map_operator"] = (key, operator)
        return operator

    def symmetrize_map(
        self, density_map: torch.Tensor, combine: str = "sum"
    ) -> torch.Tensor:
        """Apply every operation to a density map and combine the mates.

        Parameters
        ----------
        density_map : torch.Tensor
            Asymmetric-unit density, shape ``(nx, ny, nz)``, or ``(B, nx, ny, nz)`` for
            a batch of maps on one grid.
        combine : {'sum', 'max'}, default 'sum'
            ``'sum'`` for electron density, ``'max'`` for masks and boolean data.

        Returns
        -------
        torch.Tensor
            Symmetrized map, same shape as the input. Returned unchanged for a
            one-operation group.
        """
        if self.n_ops == 1:
            return density_map
        return self.map_operator(density_map.shape[-3:]).symmetrize(
            density_map, combine
        )

    def expand_map_to_P1(self, density_map: torch.Tensor) -> torch.Tensor:
        """Every symmetry mate of a density map, stacked.

        Parameters
        ----------
        density_map : torch.Tensor
            Asymmetric-unit density, shape ``(nx, ny, nz)`` or ``(B, nx, ny, nz)``.

        Returns
        -------
        torch.Tensor
            Shape ``(n_ops, nx, ny, nz)``, or ``(n_ops, B, nx, ny, nz)`` for a batch.
        """
        return self.map_operator(density_map.shape[-3:]).all_mates(density_map)

    # =========================================================================
    # Reciprocal-space extraction
    # =========================================================================

    def reciprocal_extractor(self, hkl: torch.Tensor, grid_shape: tuple):
        """Cached extractor pulling symmetrized structure factors off a grid.

        Precomputes the equivalent indices, phases and flat gather indices for a fixed
        ``hkl`` and ``grid_shape``, so each later call is one gather, multiply and sum.

        Parameters
        ----------
        hkl : torch.Tensor
            Target Miller indices, shape ``(N, 3)``.
        grid_shape : tuple of int
            Reciprocal grid dimensions ``(nx, ny, nz)``.

        Returns
        -------
        ReciprocalSymmetryExtractor
            Memoized against ``hkl``'s identity and ``grid_shape``; a different tensor
            or shape rebuilds it.
        """
        from torchref.base.reciprocal.symmetry import ReciprocalSymmetryExtractor
        from torchref.utils.caching import ParameterFingerprint

        key = tuple(int(n) for n in grid_shape)
        cached = self._cache.get("reciprocal_extractor")
        if cached is not None:
            cached_key, fingerprint, extractor = cached
            if cached_key == key and fingerprint.matches([hkl]):
                return extractor

        extractor = ReciprocalSymmetryExtractor(hkl, self, key)
        self._cache["reciprocal_extractor"] = (
            key,
            ParameterFingerprint([hkl]),
            extractor,
        )
        return extractor

    # =========================================================================
    # Cache and copy
    # =========================================================================

    def reset_cache(self) -> None:
        """Drop every derived quantity.

        Called for you by :class:`~torchref.utils.device_mixin.DeviceMixin` on any
        ``.to()``, including one targeting the current device.
        """
        self._cache = {}

    def _apply(self, fn, recurse: bool = True):
        """Clear the cache *before* the traversal moves anything.

        The base traversal walks ``__dict__`` first and invalidates caches afterwards,
        which would transfer the cached sampling grids to the new device only to
        discard them -- hundreds of megabytes of pointless copying at production grid
        sizes.
        """
        self.reset_cache()
        return super()._apply(fn, recurse)

    def copy(self) -> "Symmetry":
        """An independent copy with cloned operations and an empty cache.

        Returns
        -------
        Symmetry
            New instance; mutating its tensors cannot affect this one.
        """
        return type(self)(
            matrices=self.matrices.clone(),
            translations=self.translations.clone(),
        )

    # =========================================================================
    # Dunder
    # =========================================================================

    def __len__(self) -> int:
        """Number of symmetry operations."""
        return self.n_ops

    def __repr__(self) -> str:
        return f"Symmetry(n_ops={self.n_ops})"


__all__ = ["OriginShifts", "Symmetry", "find_fft_friendly_size", "is_fft_friendly"]
