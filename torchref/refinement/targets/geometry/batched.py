"""Geometry-restraint NLL of a batch of conformers.

Evaluates the bond, angle, chiral, torsion, omega and plane terms for ``B`` conformers
that share one :class:`~torchref.topology.restraints.Restraints`, for loops that hold
coordinates as a ``(B, n_atoms, 3)`` tensor rather than as ``B`` models. The conformers
are laid end to end as one structure of ``B * n_atoms`` atoms and the restraint indices
tiled to match, so each term is one kernel call through the code the targets use.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Union

import torch

from torchref.base.targets.bond import bond_math
from torchref.base.targets.chiral import chiral_math
from torchref.base.targets.planarity import planarity_math
from torchref.base.targets.torsion import torsion_omega_math

from .angles import _angle_nll
from .base import _restraint_group
from .planarity import _plane_groups
from .torsions import _unimodal_torsion_nll

if TYPE_CHECKING:
    from torchref.topology.restraints import Restraints


def _tile_indices(indices: torch.Tensor, batch: int, n_atoms: int) -> torch.Tensor:
    """Repeat ``(M, k)`` atom indices for each conformer ``b``, offset by
    ``b * n_atoms``."""
    offsets = n_atoms * torch.arange(batch, dtype=indices.dtype, device=indices.device)
    return (indices + offsets.view(batch, 1, 1)).flatten(0, 1)


def _tile_values(values: torch.Tensor, batch: int, xyz: torch.Tensor) -> torch.Tensor:
    """Repeat per-restraint values for each conformer, floats in the dtype of ``xyz``
    because the Triton kernels read every float input as float32 without checking."""
    if values.is_floating_point():
        values = values.to(xyz.dtype)
    return values.repeat(batch, *[1] * (values.ndim - 1))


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
    """Compute the stereochemical restraint NLL summed over a batch of conformers.

    Equals the sum over conformers of :class:`BondTarget`, :class:`AngleTarget`,
    :class:`ChiralTarget`, :class:`TorsionTarget` and :class:`PlanarityTarget`, all
    unweighted. The non-bonded terms (:class:`NonBondedTarget`,
    :class:`NonBondedHTarget`) are left out because their pair list depends on the
    conformer; the Ramachandran term is left out too.

    Parameters
    ----------
    restraints : Restraints
        Built restraints of the atoms in ``xyz``. Kept on another device than ``xyz``,
        they are copied across on every call.
    xyz : torch.Tensor
        Cartesian coordinates in Å, shape ``(n_atoms, 3)`` or ``(batch, n_atoms, 3)``,
        in the atom order of ``restraints``.
    include_torsions : bool, default True
        Include the unimodal torsion term: intra-residue, disulfide, phosphodiester
        and C-beta dihedrals.
    include_omega : bool, default True
        Include the cis/trans mixture term of the peptide omega angles.
    w_cis_proline : float, default 0.05
        Prior weight of the cis conformation at pre-proline peptide bonds. The default
        is that of :class:`TorsionTarget`.
    w_cis_general : float, default 0.0005
        Prior weight of the cis conformation at all other peptide bonds. The default is
        that of :class:`TorsionTarget`.
    return_components : bool, default False
        Return the separate terms instead of only their total.

    Returns
    -------
    torch.Tensor or dict of str to torch.Tensor
        Scalar NLL summed over conformers and terms, or a dict of scalars with keys
        ``"bond"``, ``"angle"``, ``"chiral"``, ``"torsion"``, ``"omega"``,
        ``"planarity"`` and ``"total"``. A term that is switched off, or that the
        structure has no restraints for, is 0.

    Raises
    ------
    ValueError
        If ``xyz`` has another shape, or another number of atoms than ``restraints``.
    """
    if xyz.ndim not in (2, 3) or xyz.shape[-1] != 3:
        raise ValueError(
            "xyz must have shape (n_atoms, 3) or (batch, n_atoms, 3), "
            f"got {tuple(xyz.shape)}"
        )
    n_atoms = restraints.topology.n_atoms
    # Unchecked, the tiled indices of one conformer would silently reach into the next.
    if xyz.shape[-2] != n_atoms:
        raise ValueError(
            f"xyz has {xyz.shape[-2]} atoms per conformer, the restraints {n_atoms}"
        )
    batch = 1 if xyz.ndim == 2 else xyz.shape[0]
    flat = xyz.reshape(batch * n_atoms, 3)

    def tiled(edge_type: str, origin: Optional[str] = None):
        group = _restraint_group(restraints, edge_type, origin)
        if group is None:
            return None
        return {
            key: (
                _tile_indices(value.to(flat.device), batch, n_atoms)
                if key == "indices"
                else _tile_values(value.to(flat.device), batch, flat)
            )
            for key, value in group.items()
        }

    zero = flat.new_zeros(())
    terms = dict.fromkeys(
        ("bond", "angle", "chiral", "torsion", "omega", "planarity"), zero
    )

    bond = tiled("bond", "all")
    if bond is not None:
        terms["bond"] = bond_math(
            flat, bond["indices"], bond["references"], bond["sigmas"]
        )
    angle = tiled("angle", "all")
    if angle is not None:
        terms["angle"] = _angle_nll(flat, angle)
    chiral = tiled("chiral")
    if chiral is not None:
        terms["chiral"] = chiral_math(
            flat, chiral["indices"], chiral["ideal_volumes"], chiral["sigmas"]
        )
    torsion = tiled("torsion", "all") if include_torsions else None
    if torsion is not None:
        terms["torsion"] = _unimodal_torsion_nll(restraints, flat, torsion)
    omega = tiled("torsion", "omega") if include_omega else None
    if omega is not None:
        terms["omega"] = torsion_omega_math(
            flat,
            omega["indices"],
            omega["sigmas"],
            omega["is_proline"],
            w_cis_proline,
            w_cis_general,
        )
    planes = [
        (
            _tile_indices(indices.to(flat.device), batch, n_atoms),
            _tile_values(sigmas.to(flat.device), batch, flat),
        )
        for indices, sigmas in _plane_groups(restraints)
    ]
    if planes:
        terms["planarity"] = planarity_math(flat, planes)

    total = sum(terms.values(), start=zero)
    return {**terms, "total": total} if return_components else total
