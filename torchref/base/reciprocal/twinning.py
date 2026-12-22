"""Twin laws, twin-mate indices and the twin mixture of intensities.

A two-domain (merohedral or pseudo-merohedral) twin superposes the diffraction of two
domains **incoherently**: their photons add, so the relation is linear in intensities and
has no amplitude form,

    I_obs(h) = (1 - a) I(h) + a I(T h),

with ``T`` the twin law and ``a`` the volume fraction of the second domain. Everything here
serves the gather ``I[..., twin_index]`` that evaluates ``I(T h)`` on a reflection list's
own rows: :func:`parse_twin_law` turns ``'h,-k,-h-l'`` into ``T``, :func:`build_twin_index`
finds each reflection's mate, and :func:`twin_mix` applies the mixture.
:func:`twin_structure_factors` applies it to complex structure factors, keeping
domain 1's phase.

Because the consumer is an intensity, the phase bookkeeping that
:meth:`~torchref.symmetry.spacegroup.SpaceGroup.canonicalize_hkl` also returns is
discarded: ``|F|**2`` is invariant under a phase shift and under Friedel conjugation. The
index is therefore built for Friedel-merged reflection lists only.

Estimating ``a`` is not done here; see
:mod:`torchref.refinement.model_error_estimation.twin_fraction`.
"""

import re
from typing import NamedTuple, Union

import torch

from torchref.config import get_float_dtype, get_int_dtype

__all__ = [
    "TwinIndex",
    "build_twin_index",
    "close_free_set",
    "parse_twin_law",
    "twin_mix",
    "twin_structure_factors",
]

#: Below this ``|F| / |F_twinned|`` the phase factor of :func:`twin_structure_factors`
#: is held constant in the backward pass. Its derivative grows as ``|F_twinned| / |F|``: a
#: loss of the modulus alone, where it cancels, would be left with a float32 residue of
#: ``1e-7 / 1e-3`` at this ratio and of order 1 four decades below.
_MIN_PHASE_RATIO = 1e-3

_TERM = re.compile(r"([+-]?)(\d*)([hkl])")
_COMPONENT = re.compile(r"(?:[+-]?\d*[hkl])+")


class TwinIndex(NamedTuple):
    """Each reflection's twin mate on one reflection list.

    Attributes
    ----------
    index : torch.Tensor
        ``(N,)`` integer row of the mate. The reflection's own row where it is
        self-mapped **or** where the mate is absent, so a gather never reads a foreign
        row; gate on ``found`` before trusting the value.
    found : torch.Tensor
        ``(N,)`` bool, the mate is on the list. True where ``T h`` is
        symmetry-equivalent to ``h``: twinning is the identity there.
    """

    index: torch.Tensor
    found: torch.Tensor


def parse_twin_law(expr: str) -> torch.Tensor:
    """Parse a twin law such as ``'h,-k,-h-l'`` into its integer matrix.

    Parameters
    ----------
    expr : str
        Three comma-separated components, each a signed sum of ``h``, ``k``, ``l``
        (case-insensitive, an optional integer coefficient per term, e.g. ``'-h-2k'``).

    Returns
    -------
    torch.Tensor
        ``(3, 3)`` matrix ``T`` in the configured int dtype, with ``T @ (h, k, l)`` the
        index of the twin-related reflection.

    Raises
    ------
    ValueError
        If the expression is malformed, ``|det T| != 1`` (not a lattice operator), or
        ``T`` is not an involution. A two-domain twin law satisfies ``T @ T == I``; the
        mate of the mate must be the reflection itself.
    """
    parts = [p.strip() for p in expr.split(",")]
    if len(parts) != 3:
        raise ValueError(
            f"twin law needs three comma-separated components, got {len(parts)}: {expr!r}"
        )
    T = torch.zeros((3, 3), dtype=get_int_dtype())
    for i, part in enumerate(parts):
        compact = part.replace(" ", "").replace("*", "").lower()
        if not _COMPONENT.fullmatch(compact):
            raise ValueError(
                f"component {i} of twin law {expr!r} is not a signed sum of h, k, l: "
                f"{part!r}"
            )
        terms = _TERM.findall(compact)
        for sign, coeff, var in terms:
            value = int(coeff) if coeff else 1
            T[i, "hkl".index(var)] += -value if sign == "-" else value
    det = round(float(torch.linalg.det(T.to(get_float_dtype()))))
    if abs(det) != 1:
        raise ValueError(
            f"twin law {expr!r} has determinant {det}; a lattice operator needs |det| = 1"
        )
    if not torch.equal(T @ T, torch.eye(3, dtype=T.dtype)):
        raise ValueError(
            f"twin law {expr!r} is not an involution (T @ T != I), so it does not "
            "describe a two-domain twin"
        )
    return T


def _pack(hkl: torch.Tensor) -> torch.Tensor:
    """One order-preserving integer key per Miller index row."""
    # dtype-ok: the packed key (2*off+1)**3 overflows int32 past |index| ~ 645, and
    # searchsorted needs both operands in one dtype.
    h = hkl.to(torch.int64)
    off = int(h.abs().max()) + 1
    base = 2 * off + 1
    return ((h[:, 0] + off) * base + (h[:, 1] + off)) * base + (h[:, 2] + off)


def build_twin_index(hkl: torch.Tensor, T: torch.Tensor, spacegroup) -> TwinIndex:
    """Find each reflection's twin mate on ``hkl``.

    Parameters
    ----------
    hkl : torch.Tensor
        ``(N, 3)`` integer Miller indices, each the canonical ASU representative of its
        class (what :class:`~torchref.io.datasets.collection.DatasetCollection` and
        :class:`~torchref.io.ReflectionData` hold), Friedel mates merged.
    T : torch.Tensor
        ``(3, 3)`` twin law from :func:`parse_twin_law`.
    spacegroup : SpaceGroup
        Supplies ``canonicalize_hkl``: ``T h`` generally lands outside the ASU and is
        mapped back before the lookup.

    Returns
    -------
    TwinIndex
        Mate row and whether it was found.

    Raises
    ------
    ValueError
        If ``hkl`` is not ``(N, 3)`` or holds two rows of one symmetry class (an
        anomalous list with Friedel mates kept apart, or a list not reduced to the ASU),
        for which "the mate's row" is ambiguous. If ``T`` relates no two reflections of
        the list: every ``T h`` is symmetry-equivalent to ``h`` (``T`` is the identity or
        belongs to the Laue group), or no mate was measured. If the mate of a mate is not
        the reflection itself: ``T`` then does not map the Laue group onto itself, so
        ``I(T h)`` depends on which equivalent of ``h`` is listed.

    Notes
    -----
    Runs on CPU (one canonicalisation and one sort) and returns on ``hkl``'s device.
    Build it once per reflection list; it does not depend on the twin fraction.
    """
    if hkl.ndim != 2 or hkl.shape[1] != 3:
        raise ValueError(f"hkl must be (N, 3), got {tuple(hkl.shape)}")
    device = hkl.device
    idt = get_int_dtype()
    ref = hkl.to(idt).cpu()
    n = len(ref)

    ref_canon, _, _, _ = spacegroup.canonicalize_hkl(ref, sort=False)
    ref_keys = _pack(torch.cat([ref, ref_canon.to(idt).cpu()]))
    if not torch.equal(ref_keys[:n], ref_keys[n:]):
        raise ValueError(
            "hkl is not reduced to canonical ASU representatives; reduce it (e.g. with "
            "SpaceGroup.canonicalize_hkl) before building a twin index"
        )
    mates = ref @ T.to(idt).cpu().T
    mate_canon, _, _, _ = spacegroup.canonicalize_hkl(mates, sort=False)
    keys = _pack(torch.cat([ref, mate_canon.to(idt).cpu()]))
    ref_keys, mate_keys = keys[:n], keys[n:]

    order = torch.argsort(ref_keys)
    sorted_keys = ref_keys[order]
    if n > 1 and bool((sorted_keys[1:] == sorted_keys[:-1]).any()):
        raise ValueError(
            "hkl holds more than one row per symmetry class (Friedel mates kept apart?); "
            "a twin index needs a Friedel-merged list"
        )
    pos = torch.searchsorted(sorted_keys, mate_keys).clamp(max=n - 1)
    hit = sorted_keys[pos] == mate_keys
    own = torch.arange(n, dtype=order.dtype)
    index = torch.where(hit, order[pos], own)
    if not torch.equal(index[index], own):
        raise ValueError(
            f"the twin law {T.tolist()} does not map the symmetry of {spacegroup.hm} onto "
            "itself: equivalents of one reflection get different twin mates"
        )
    if bool((index == own).all()):
        law = T.tolist()
        if bool(hit.all()):
            raise ValueError(
                f"the twin law {law} maps every reflection onto a symmetry equivalent of "
                f"itself in {spacegroup.hm}: it is a symmetry of the crystal's own "
                "diffraction, not a twin law"
            )
        raise ValueError(
            f"the twin law {law} relates no two reflections of this list: the mate of "
            "every reflection it does not map onto itself is unmeasured"
        )
    return TwinIndex(index.to(idt).to(device), hit.to(device))


def twin_mix(
    intensity: torch.Tensor,
    twin_index: torch.Tensor,
    twin_fraction: Union[float, torch.Tensor],
) -> torch.Tensor:
    """Apply the two-domain twin mixture ``(1 - a) I(h) + a I(T h)``.

    Parameters
    ----------
    intensity : torch.Tensor
        ``(..., N)`` intensities on the reflection list ``twin_index`` was built for,
        reflections on the last axis. Must be intensities: twinning is incoherent and
        has no amplitude form.
    twin_index : torch.Tensor
        ``(N,)`` mate rows, :attr:`TwinIndex.index`.
    twin_fraction : float or torch.Tensor
        ``a``, the second domain's volume fraction; a 0-d tensor keeps the result
        differentiable in ``a``.

    Returns
    -------
    torch.Tensor
        Same shape as ``intensity``. Differentiable in ``intensity`` through both the
        ``h`` and the ``T h`` term.
    """
    return intensity + twin_fraction * (intensity[..., twin_index] - intensity)


def twin_structure_factors(
    F: torch.Tensor, twin_index: torch.Tensor, twin_fraction: float
) -> torch.Tensor:
    """The root of the twin-mixed ``|F|**2``, carried on the phase of ``F``.

    Parameters
    ----------
    F : torch.Tensor
        ``(..., N)`` untwinned structure factors, complex or real, reflections on the
        last axis.
    twin_index : torch.Tensor
        ``(N,)`` mate rows, :attr:`TwinIndex.index`.
    twin_fraction : float
        ``a``, the second domain's volume fraction.

    Returns
    -------
    torch.Tensor
        Same shape as ``F``, and ``F`` itself at ``a = 0``. Where ``F = 0`` the domain
        has no phase and the output takes phase 0; its modulus is ``sqrt(a) |F(T h)|``,
        and the gradient of the modulus is finite, 0 in ``F(h)``. Where both domains
        vanish output and gradient are 0.

    Raises
    ------
    ValueError
        If ``F`` does not cover the full list ``twin_index`` was built for.
    """
    if F.shape[-1] != len(twin_index):
        raise ValueError(
            f"twinning needs the full reflection list ({len(twin_index)} rows), got "
            f"{F.shape[-1]}: the mixture gathers each reflection's mate"
        )
    if twin_fraction == 0.0:
        return F
    I = (F * F.conj()).real if F.is_complex() else F * F
    mixed = twin_mix(I, twin_index, twin_fraction)
    # sqrt has no derivative at 0, and torch.where would let its NaN through.
    lit = mixed > 0
    amplitude = torch.sqrt(torch.where(lit, mixed, torch.ones_like(mixed))) * lit

    modulus = F.abs()
    weak = modulus <= _MIN_PHASE_RATIO * amplitude.detach()
    safe = torch.where(weak, torch.ones_like(modulus), modulus)
    fixed = F.detach() / torch.where(modulus > 0, modulus, 1.0).detach()
    fixed = torch.where(modulus > 0, fixed, torch.ones_like(fixed))
    return amplitude * torch.where(weak, fixed, F / safe)


def close_free_set(
    free: torch.Tensor, twin_index: torch.Tensor, found: torch.Tensor
) -> torch.Tensor:
    """Close a free set under the twin law: free if the reflection or its mate is free.

    Under a twinned model a free reflection is predicted from its mate's intensity too,
    so a mate in the working set leaks it into the fit and R-free becomes optimistic.
    A free set drawn without regard to twinning splits most pairs, and closing it
    roughly doubles it.

    Parameters
    ----------
    free : torch.Tensor
        ``(N,)`` bool, True for free (test-set) reflections.
    twin_index, found : torch.Tensor
        From :func:`build_twin_index` on the same reflection list.

    Returns
    -------
    torch.Tensor
        ``(N,)`` bool, a superset of ``free`` that holds both members of every pair.
    """
    free = free.to(torch.bool)
    return free | (found & free[twin_index])
