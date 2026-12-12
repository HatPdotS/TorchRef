"""Vectorized geometry-restraint NLL evaluation over coordinate ensembles.

Evaluates TorchRef's stereochemical restraints (bonds, angles, chirals,
unimodal torsions, peptide omega cis/trans mixtures, and planes) across a
batch of ``B`` conformers sharing one :class:`~torchref.topology.restraints.Restraints`
object in a single call per restraint type. Tiling the restraint index tables
across members lets CUDA float32 inputs dispatch once to the Triton kernels
instead of launching ``B`` separate passes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Union

import torch

from torchref.base.targets._common import DEG2RAD, torsions_from_xyz
from torchref.base.targets._dispatch import use_triton
from torchref.base.targets.angle import angle_math
from torchref.base.targets.bond import bond_math
from torchref.base.targets.chiral import chiral_math
from torchref.base.targets.planarity import planarity_math
from torchref.base.targets.torsion import torsion_omega_math
from torchref.refinement.targets.geometry.torsions import _von_mises_nll

if TYPE_CHECKING:
    from torchref.topology.restraints import Restraints


def _tile_indices(indices: torch.Tensor, batch: int, n_atoms: int) -> torch.Tensor:
    """Replicate ``(M, k)`` atom indices across ``batch`` conformers with ``b * n_atoms`` offsets."""
    if batch == 1:
        return indices
    offsets = (
        torch.arange(batch, dtype=indices.dtype, device=indices.device) * n_atoms
    ).view(batch, 1, 1)
    return (indices.unsqueeze(0) + offsets).reshape(-1, indices.shape[1])


def _repeat_1d(tensor: torch.Tensor, batch: int) -> torch.Tensor:
    """Repeat a 1-D restraint parameter tensor ``batch`` times without copying when ``batch == 1``."""
    return tensor if batch == 1 else tensor.repeat(batch)


def batched_geometry_nll(
    restraints: "Restraints",
    xyz: torch.Tensor,
    *,
    include_torsions: bool = True,
    include_omega: bool = True,
    w_cis_proline: float = 0.05,
    w_cis_general: float = 0.0005,
    return_components: bool = False,
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    """Summed stereochemical restraint NLL over a single structure or conformer batch.

    Matches the sum of :class:`BondTarget`, :class:`AngleTarget`,
    :class:`ChiralTarget`, :class:`TorsionTarget`, and :class:`PlanarityTarget`
    evaluated on every conformer in ``xyz``, while tiling indices so each
    restraint family runs in one vectorized/Triton pass. Non-bonded and
    Ramachandran terms are excluded (non-bonded pair lists are pose-dependent
    in the crystal).

    Parameters
    ----------
    restraints : Restraints
        Prebuilt restraint set matching the atom ordering of ``xyz``.
    xyz : torch.Tensor
        Cartesian coordinates in Å, shape ``(n_atoms, 3)`` or
        ``(batch, n_atoms, 3)``. Gradients flow cleanly back to ``xyz``.
    include_torsions : bool, default True
        Include intra-residue and disulfide unimodal von Mises torsion NLL.
    include_omega : bool, default True
        Include peptide-bond omega cis/trans von Mises mixture NLL.
    w_cis_proline : float, default 0.05
        Prior weight for cis conformation at pre-proline peptide bonds.
    w_cis_general : float, default 0.0005
        Prior weight for cis conformation at non-proline peptide bonds.
    return_components : bool, default False
        If True, return a dict mapping ``"bond"``, ``"angle"``, ``"chiral"``,
        ``"torsion"``, ``"omega"``, ``"planarity"``, and ``"total"`` to their
        scalar NLL tensors; otherwise return only the scalar total.

    Returns
    -------
    torch.Tensor or dict of str to torch.Tensor
        Scalar summed NLL across all conformers and active restraint families,
        or the component dictionary when ``return_components=True``.

    Raises
    ------
    ValueError
        If ``xyz`` does not have shape ``(n_atoms, 3)`` or
        ``(batch, n_atoms, 3)``.
    """
    if xyz.ndim == 2 and xyz.shape[-1] == 3:
        batch, n_atoms = 1, int(xyz.shape[0])
        flat = xyz.contiguous()
    elif xyz.ndim == 3 and xyz.shape[-1] == 3:
        batch, n_atoms = int(xyz.shape[0]), int(xyz.shape[1])
        flat = xyz.reshape(batch * n_atoms, 3).contiguous()
    else:
        raise ValueError(
            f"xyz must have shape (n_atoms, 3) or (batch, n_atoms, 3), got {tuple(xyz.shape)}"
        )

    device = flat.device
    dtype = flat.dtype
    zero = flat.new_zeros(())
    rdict = restraints.restraints

    # --- Bonds ---
    bond = rdict.get("bond", {}).get("all")
    if bond is not None and len(bond["indices"]) > 0:
        idx = _tile_indices(bond["indices"].to(device=device), batch, n_atoms)
        refs = _repeat_1d(bond["references"].to(device=device, dtype=dtype), batch)
        sigmas = _repeat_1d(bond["sigmas"].to(device=device, dtype=dtype), batch)
        bond_loss = bond_math(flat, idx, refs, sigmas)
    else:
        bond_loss = zero

    # --- Angles (stored in degrees; angle_math works in radians) ---
    angle = rdict.get("angle", {}).get("all")
    if angle is not None and len(angle["indices"]) > 0:
        idx = _tile_indices(angle["indices"].to(device=device), batch, n_atoms)
        refs = _repeat_1d(angle["references"].to(device=device, dtype=dtype) * DEG2RAD, batch)
        sigmas = _repeat_1d(angle["sigmas"].to(device=device, dtype=dtype) * DEG2RAD, batch)
        angle_loss = angle_math(flat, idx, refs, sigmas)
    else:
        angle_loss = zero

    # --- Chirals ---
    chiral = rdict.get("chiral")
    if chiral is not None and "indices" in chiral and len(chiral["indices"]) > 0:
        idx = _tile_indices(chiral["indices"].to(device=device), batch, n_atoms)
        vols = _repeat_1d(chiral["ideal_volumes"].to(device=device, dtype=dtype), batch)
        sigmas = _repeat_1d(chiral["sigmas"].to(device=device, dtype=dtype), batch)
        chiral_loss = chiral_math(flat, idx, vols, sigmas)
    else:
        chiral_loss = zero

    # --- Unimodal torsions ---
    torsion = rdict.get("torsion", {}).get("all") if include_torsions else None
    if torsion is not None and len(torsion["indices"]) > 0:
        idx = _tile_indices(torsion["indices"].to(device=device), batch, n_atoms)
        refs = _repeat_1d(torsion["references"].to(device=device, dtype=dtype), batch)
        sigmas = _repeat_1d(torsion["sigmas"].to(device=device, dtype=dtype), batch)
        periods = _repeat_1d(torsion["periods"].to(device=device), batch)
        if use_triton(flat):
            from torchref.base.targets.triton.torsion import (
                torsion_unimodal_full_math_triton,
            )

            torsion_loss = torsion_unimodal_full_math_triton(
                flat, idx, refs, sigmas, periods
            )
        else:
            calc_deg = torsions_from_xyz(flat, idx)
            diff_rad = (calc_deg - refs) * DEG2RAD
            wrapped = restraints._wrap_torsion_periodicity(diff_rad, periods)
            torsion_loss = _von_mises_nll(wrapped, sigmas).sum()
    else:
        torsion_loss = zero

    # --- Peptide omega cis/trans mixture ---
    omega = rdict.get("torsion", {}).get("omega") if include_omega else None
    if omega is not None and len(omega["indices"]) > 0:
        idx = _tile_indices(omega["indices"].to(device=device), batch, n_atoms)
        sigmas = _repeat_1d(omega["sigmas"].to(device=device, dtype=dtype), batch)
        is_proline = _repeat_1d(omega["is_proline"].to(device=device), batch)
        omega_loss = torsion_omega_math(
            flat, idx, sigmas, is_proline, w_cis_proline, w_cis_general
        )
    else:
        omega_loss = zero

    # --- Planarity (skip <=3-atom planes: coplanar by construction) ---
    plane_buckets = []
    for plane_data in rdict.get("plane", {}).values():
        p_idx = plane_data.get("indices")
        p_sig = plane_data.get("sigmas")
        if p_idx is None or len(p_idx) == 0 or p_idx.shape[1] <= 3:
            continue
        tiled_idx = _tile_indices(p_idx.to(device=device), batch, n_atoms)
        tiled_sig = (
            p_sig.to(device=device, dtype=dtype)
            if batch == 1
            else p_sig.to(device=device, dtype=dtype).repeat(batch, 1)
        )
        plane_buckets.append((tiled_idx, tiled_sig))
    planarity_loss = planarity_math(flat, plane_buckets) if plane_buckets else zero

    total = (
        bond_loss
        + angle_loss
        + chiral_loss
        + torsion_loss
        + omega_loss
        + planarity_loss
    )
    if return_components:
        return {
            "bond": bond_loss,
            "angle": angle_loss,
            "chiral": chiral_loss,
            "torsion": torsion_loss,
            "omega": omega_loss,
            "planarity": planarity_loss,
            "total": total,
        }
    return total


__all__ = ["batched_geometry_nll"]
