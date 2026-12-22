"""Crystallographic pose equivalence up to symmetry, lattice and origin shifts.

With reflection amplitudes alone (fixed indexing), a molecule's placement in
the crystal is defined up to:

* a space-group operation ``(R, s)`` -- the same crystal,
* a lattice translation (including centring vectors) -- the same crystal,
* an allowed origin shift ``t`` satisfying ``(I - R) t in Z^3 + centring`` for
  every operation, which multiplies every ``F(h)`` by ``exp(2 pi i h.t)`` and
  leaves ``|F(h)|`` unchanged (discrete cosets plus continuous shifts along
  polar axes).

A pose ``(R, p)`` places centred model-frame coordinates ``x`` in the crystal
as ``R (x - c) + p``, where ``R`` is a ``(3, 3)`` Cartesian rotation and ``p``
is the ``(3,)`` Cartesian centroid position in Å.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch

from torchref.base.alignment.rotation import rotation_angle_deg

if TYPE_CHECKING:
    from torchref.symmetry.cell import Cell
    from torchref.symmetry.symmetry import Symmetry


@dataclass(frozen=True)
class EquivalentPose:
    """Cartesian rigid map ``x' = x @ rotation.T + translation`` to a crystal-equivalent pose.

    Attributes
    ----------
    rotation : torch.Tensor
        Cartesian rotation matrix of shape ``(3, 3)``.
    translation : torch.Tensor
        Cartesian translation vector of shape ``(3,)`` in Å.
    com_distance : float
        Cartesian distance ``||COM'||`` in Å from the origin after the map.
    op_index : int
        Index of the space-group operation applied.
    origin_shift : torch.Tensor
        Total fractional origin shift (discrete + continuous) of shape ``(3,)``.
    lattice_shift : torch.Tensor
        Integer fractional lattice translation applied, shape ``(3,)``.
    """

    rotation: torch.Tensor
    translation: torch.Tensor
    com_distance: float
    op_index: int
    origin_shift: torch.Tensor
    lattice_shift: torch.Tensor


def _polar_cartesian_projector(
    B: np.ndarray,
    continuous_frac: np.ndarray,
) -> np.ndarray:
    """Orthogonal projector ``I - Q Q^T`` removing Cartesian polar displacements."""
    eye = np.eye(3, dtype=np.float64)
    if len(continuous_frac) == 0:
        return eye
    polar_cart = B @ continuous_frac.T  # (3, D)
    q, _ = np.linalg.qr(polar_cart)  # (3, D), orthonormal columns
    return eye - q @ q.T


def _lattice_neighbours(B: np.ndarray, continuous_frac: np.ndarray) -> np.ndarray:
    """Integer offsets that contain the shortest image of any rounded residual.

    For every ``g`` in ``[-1/2, 1/2]^3`` some returned ``m`` minimises
    ``|P B (g + m)|`` over all of ``Z^3``, where ``P`` projects out the polar
    directions. The fixed ``{-1, 0, 1}^3`` box has this property only for
    near-reduced cells.

    The bound: the minimum is at most ``r``, the largest ``|P B g|`` over the box
    (reached at a corner). Adding a lattice vector along a polar axis leaves the
    projected length alone, so a minimiser exists whose polar part is at most
    ``s``, half the summed lengths of the polar lattice vectors. Its full length is
    then at most ``hypot(r, s)``, and component ``i`` of a vector of length ``L`` is
    at most ``L`` times the norm of row ``i`` of ``B^-1``.

    Parameters
    ----------
    B : numpy.ndarray
        Fractional-to-Cartesian matrix in Å, shape ``(3, 3)``.
    continuous_frac : numpy.ndarray
        Fractional polar directions in reduced row echelon form up to row scale, as
        in :attr:`OriginShifts.continuous`, shape ``(D, 3)``.

    Returns
    -------
    numpy.ndarray
        Integer-valued float64 offsets of shape ``(M, 3)``.
    """
    corners = np.array(list(product((-0.5, 0.5), repeat=3)))
    projector = _polar_cartesian_projector(B, continuous_frac)
    r = np.linalg.norm(corners @ B.T @ projector, axis=1).max()
    s = 0.0
    for v in continuous_frac:
        lattice_vector = v / v[np.flatnonzero(np.abs(v) > 1e-6)[0]]
        if not np.allclose(lattice_vector, np.round(lattice_vector), atol=1e-5):
            raise ValueError(f"polar direction {v} is not a lattice direction")
        s += 0.5 * np.linalg.norm(B @ lattice_vector)
    reach = np.hypot(r, s) * np.linalg.norm(np.linalg.inv(B), axis=1)
    # |g + m| <= reach and |g| <= 1/2; the slack covers rounding in the bound.
    limits = np.floor(reach + 0.5 + 1e-6).astype(int)
    return np.array(
        list(product(*(range(-k, k + 1) for k in limits))), dtype=np.float64
    )


def equivalent_poses(
    xyz: torch.Tensor,
    cell: "Cell",
    spacegroup: "Symmetry",
    weights: Optional[torch.Tensor] = None,
    *,
    proper_only: bool = False,
) -> list[EquivalentPose]:
    """Enumerate every symmetry- and origin-shift-equivalent placement of ``xyz``.

    For each ``(space-group operation, discrete origin shift)`` pair, selects the
    integer lattice translation and continuous polar shift that bring the
    (weighted) centroid closest to the Cartesian origin.

    Parameters
    ----------
    xyz : torch.Tensor
        Cartesian atomic coordinates in Å, shape ``(N, 3)``.
    cell : Cell
        Crystal unit cell.
    spacegroup : Symmetry
        Space group (or general :class:`~torchref.symmetry.Symmetry`).
    weights : torch.Tensor, optional
        Non-negative per-atom weights of shape ``(N,)`` for the centroid (e.g.
        atomic masses). Uniform if ``None``.
    proper_only : bool, default False
        Skip improper operations (``det(R) < 0``) in centrosymmetric groups.

    Returns
    -------
    list of EquivalentPose
        One entry per ``(operation, discrete_origin_shift)`` pair; all tensors
        live on ``xyz.device`` with ``xyz.dtype``.

    Notes
    -----
    In a cell rounded away from its symmetry the fractional operation is not quite
    rigid. The map returned is the nearest rotation, placed so the centroid lands
    exactly where the fractional operation puts it.
    """
    if xyz.ndim != 2 or xyz.shape[-1] != 3:
        raise ValueError(f"xyz must have shape (N, 3), got {tuple(xyz.shape)}")

    out_dtype = xyz.dtype
    out_device = xyz.device

    xyz_np = xyz.detach().cpu().numpy().astype(np.float64)
    if weights is None:
        com = xyz_np.mean(axis=0)
    else:
        w = weights.detach().cpu().numpy().astype(np.float64).reshape(-1)
        if w.shape[0] != xyz_np.shape[0]:
            raise ValueError(
                f"weights length {w.shape[0]} does not match N={xyz_np.shape[0]}"
            )
        w_sum = float(w.sum())
        if w_sum <= 0.0:
            raise ValueError("weights must have positive sum")
        com = (w[:, None] * xyz_np).sum(axis=0) / w_sum

    B = cell.fractional_matrix.detach().cpu().numpy().astype(np.float64)
    B_inv = np.linalg.inv(B)
    R_frac = spacegroup.matrices.detach().cpu().numpy().astype(np.float64)
    s_frac = spacegroup.translations.detach().cpu().numpy().astype(np.float64)
    R_cart_all = (
        spacegroup.cartesian_rotations(cell, unique=False, proper_only=False)
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    shifts = spacegroup.allowed_origin_shifts()
    disc = shifts.discrete.detach().cpu().numpy().astype(np.float64)
    cont = shifts.continuous.detach().cpu().numpy().astype(np.float64)
    polar_basis_cart = B @ cont.T if len(cont) else None  # (3, D)
    neighbours = _lattice_neighbours(B, cont)  # (M, 3)

    cf = B_inv @ com
    out: list[EquivalentPose] = []

    for op_idx, (r_f, s_f, r_c) in enumerate(zip(R_frac, s_frac, R_cart_all)):
        if proper_only and np.linalg.det(r_c) < 0.0:
            continue
        for o in disc:
            c1 = r_f @ cf + s_f + o
            n0 = -np.round(c1)
            f_all = c1[None, :] + n0[None, :] + neighbours  # (M, 3)

            if polar_basis_cart is not None:
                # Project each candidate's Cartesian COM orthogonally onto the
                # continuous polar subspace: lam = -lstsq(B D^T, B f).
                cart_all = f_all @ B.T  # (M, 3)
                lam, _, _, _ = np.linalg.lstsq(
                    polar_basis_cart, -cart_all.T, rcond=None
                )  # (D, M)
                cshifts = lam.T @ cont  # (M, 3)
                f_proj = f_all + cshifts
            else:
                cshifts = np.zeros_like(f_all)
                f_proj = f_all

            dists = np.linalg.norm(f_proj @ B.T, axis=-1)
            # Offsets along a polar axis tie; take the one with the least polar shift.
            tied = np.flatnonzero(dists <= dists.min() + 1e-6)
            best_idx = int(tied[np.argmin(np.linalg.norm(cshifts[tied], axis=-1))])
            best_dist = float(dists[best_idx])
            best_n = n0 + neighbours[best_idx]
            best_cshift = cshifts[best_idx]
            translation = B @ (c1 + best_n + best_cshift) - r_c @ com

            out.append(
                EquivalentPose(
                    rotation=torch.tensor(r_c, dtype=out_dtype, device=out_device),
                    translation=torch.tensor(
                        translation, dtype=out_dtype, device=out_device
                    ),
                    com_distance=best_dist,
                    op_index=op_idx,
                    origin_shift=torch.tensor(
                        o + best_cshift, dtype=out_dtype, device=out_device
                    ),
                    lattice_shift=torch.tensor(
                        best_n, dtype=out_dtype, device=out_device
                    ),
                )
            )

    return out


def pose_distance(
    rotation_1: torch.Tensor,
    position_1: torch.Tensor,
    rotation_2: torch.Tensor,
    position_2: torch.Tensor,
    cell: "Cell",
    spacegroup: "Symmetry",
    *,
    angle_tol_deg: float = 1e-3,
) -> tuple[float, float]:
    """Smallest ``(rotation_deg, shift_angstrom)`` between two crystal poses.

    Minimises over all handedness-compatible space-group operations, discrete
    allowed origin shifts, integer lattice translations, and continuous polar
    shifts. Operations whose residual rotation lies within ``angle_tol_deg`` of
    the minimum (including all lattice-centring mates sharing that rotation) are
    all tested for the smallest centroid shift.

    Parameters
    ----------
    rotation_1, rotation_2 : torch.Tensor
        Cartesian rotation matrices of shape ``(3, 3)`` mapping the centred
        model frame into the crystal frame.
    position_1, position_2 : torch.Tensor
        Cartesian centroid positions in Å of shape ``(3,)`` in the crystal
        frame.
    cell : Cell
        Crystal unit cell.
    spacegroup : Symmetry
        Space group (or general :class:`~torchref.symmetry.Symmetry`).
    angle_tol_deg : float, default 1e-3
        Window in degrees above the minimum rotation angle within which
        operations compete on translational distance.

    Returns
    -------
    angle_deg : float
        Minimum residual rotation angle in degrees.
    shift_angstrom : float
        Minimum residual Cartesian centroid distance in Å (orthogonal to any
        continuous polar axes).
    """
    B = cell.fractional_matrix.detach().cpu().numpy().astype(np.float64)
    B_inv = np.linalg.inv(B)
    R_cart = (
        spacegroup.cartesian_rotations(cell, unique=False, proper_only=False)
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    R_frac = spacegroup.matrices.detach().cpu().numpy().astype(np.float64)
    s_frac = spacegroup.translations.detach().cpu().numpy().astype(np.float64)

    r1 = rotation_1.detach().cpu().numpy().astype(np.float64)
    r2 = rotation_2.detach().cpu().numpy().astype(np.float64)
    p1 = position_1.detach().cpu().numpy().astype(np.float64)
    p2 = position_2.detach().cpu().numpy().astype(np.float64)

    # Only operations matching det(r1) * det(r2) keep r2^T @ R_cart @ r1 in SO(3).
    parity = 1.0 if np.linalg.det(r1) * np.linalg.det(r2) >= 0.0 else -1.0
    valid_ops = np.flatnonzero(np.linalg.det(R_cart) * parity > 0.0)
    if len(valid_ops) == 0:
        raise ValueError(
            "No space-group operation has compatible handedness for the given rotations."
        )

    rel_rot = np.einsum("ij,sjk,kl->sil", r2.T, R_cart[valid_ops], r1)
    angles = (
        rotation_angle_deg(
            torch.tensor(rel_rot, dtype=torch.float64)  # dtype-ok: 3x3 angle on CPU host
        )
        .numpy()
    )
    min_angle = float(angles.min())
    best_mask = angles <= min_angle + angle_tol_deg

    shifts = spacegroup.allowed_origin_shifts()
    disc = shifts.discrete.detach().cpu().numpy().astype(np.float64)  # (O, 3)
    cont = shifts.continuous.detach().cpu().numpy().astype(np.float64)  # (D, 3)
    polar_proj = _polar_cartesian_projector(B, cont)  # (3, 3)

    neighbours = _lattice_neighbours(B, cont)  # (M, 3)

    p1_frac = B_inv @ p1
    p2_frac = B_inv @ p2
    best_shift = float("inf")
    best_angle = min_angle

    for local_idx in np.flatnonzero(best_mask):
        op_idx = int(valid_ops[local_idx])
        mapped_frac = R_frac[op_idx] @ p1_frac + s_frac[op_idx]
        # Residual fractional offsets for every discrete origin shift: (O, 3).
        base = p2_frac[None, :] - (mapped_frac[None, :] + disc)
        base = base - np.round(base)
        cand_frac = base[:, None, :] + neighbours[None, :, :]  # (O, M, 3)
        cand_cart = cand_frac @ B.T @ polar_proj  # (O, M, 3)
        dist = float(np.linalg.norm(cand_cart, axis=-1).min())
        if dist < best_shift:
            best_shift = dist
            best_angle = float(angles[local_idx])

    return best_angle, best_shift


def poses_equivalent(
    rotation_1: torch.Tensor,
    position_1: torch.Tensor,
    rotation_2: torch.Tensor,
    position_2: torch.Tensor,
    cell: "Cell",
    spacegroup: "Symmetry",
    *,
    max_angle_deg: float = 3.0,
    max_shift: float = 1.5,
) -> bool:
    """Whether two crystal poses are symmetry-equivalent within tolerance.

    Parameters
    ----------
    rotation_1, rotation_2 : torch.Tensor
        Cartesian rotation matrices of shape ``(3, 3)``.
    position_1, position_2 : torch.Tensor
        Cartesian centroid positions in Å of shape ``(3,)``.
    cell : Cell
        Crystal unit cell.
    spacegroup : Symmetry
        Space group (or general :class:`~torchref.symmetry.Symmetry`).
    max_angle_deg : float, default 3.0
        Maximum residual rotation angle in degrees.
    max_shift : float, default 1.5
        Maximum residual centroid displacement in Å.

    Returns
    -------
    bool
        True if :func:`pose_distance` lies within both tolerances.
    """
    angle, shift = pose_distance(
        rotation_1, position_1, rotation_2, position_2, cell, spacegroup
    )
    return angle <= max_angle_deg and shift <= max_shift


__all__ = [
    "EquivalentPose",
    "equivalent_poses",
    "pose_distance",
    "poses_equivalent",
]
