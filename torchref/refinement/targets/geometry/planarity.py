"""Planarity restraint on the deviation of each atom from its best-fit plane."""

import torch
from typing import TYPE_CHECKING, Dict, List, Tuple

from torchref.utils.stats import (
    VERBOSITY_DEBUG,
    VERBOSITY_DETAILED,
    VERBOSITY_STANDARD,
    stat,
)

from .base import GeometryTarget

if TYPE_CHECKING:
    from torchref.model.model import Model
    from torchref.topology.restraints import Restraints


def _plane_normals(centered: torch.Tensor) -> torch.Tensor:
    """Unit plane normals (P, 3) from mean-centred coordinates (P, N, 3), by SVD.

    The smallest right singular vector is the minimum-variance direction. SVD needs no
    jitter -- backward-stable even rank-deficient, never raises on finite input -- and
    runs in the input dtype, which is enough for O(Å) coordinates. The result is
    detached; the caller must still wrap the call in ``torch.no_grad()``.
    """
    _U, _S, Vh = torch.linalg.svd(centered.detach(), full_matrices=False)
    return Vh[:, -1, :]


def _plane_groups(
    restraints: "Restraints",
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """``(indices, sigmas)`` of each plane-size bucket, without the planes of three or
    fewer atoms, which are coplanar by construction."""
    groups = []
    for plane_data in restraints.restraints.get("plane", {}).values():
        indices = plane_data.get("indices")
        if indices is None or len(indices) == 0 or indices.shape[1] <= 3:
            continue
        groups.append((indices, plane_data.get("sigmas")))
    return groups


class PlanarityTarget(GeometryTarget):
    """
    Planarity restraint target (Gaussian NLL).

    Per planar group (aromatic rings, peptide planes), ``d_i`` is atom i's distance from
    the best-fit plane and the loss is ``0.5·(d_i/σ_i)² + log σ_i + 0.5·log 2π``.

    The plane normal is the minimum-variance direction from an SVD (see
    :func:`_plane_normals`) and is **detached**, so gradients flow through the deviation
    projection only -- as in SHELXL, Phenix and Refmac, and what avoids NaN gradients at
    exact coplanarity. Groups of <= 3 atoms are skipped: three points are coplanar by
    construction, so they carry no signal.
    """

    name: str = "geometry/planarity"

    def __init__(self, model: "Model" = None):
        super().__init__(model)

    def forward(self) -> torch.Tensor:
        """Summed planarity NLL over plane-size buckets; 0.0 when there are no planes."""
        from torchref.base.targets.planarity import planarity_math
        xyz = self.model.xyz()

        plane_groups = _plane_groups(self.restraints)
        if not plane_groups:
            return xyz.new_zeros(())
        return planarity_math(xyz, plane_groups)

    def stats(self) -> Dict[str, any]:
        """Get planarity restraint statistics."""
        xyz = self.model.xyz()

        if "plane" not in self.restraints.restraints:
            return {}

        all_deviations = []
        all_sigmas = []

        for _key, plane_data in self.restraints.restraints["plane"].items():
            indices = plane_data.get("indices")
            sigmas = plane_data.get("sigmas")

            if indices is None or len(indices) == 0:
                continue

            n_atoms = indices.shape[1]
            if n_atoms <= 3:
                continue

            positions = xyz[indices]
            centroids = positions.mean(dim=1, keepdim=True)
            centered = positions - centroids

            normals = _plane_normals(centered).to(xyz.dtype)

            deviations = torch.abs(torch.einsum("paj,pj->pa", centered, normals))

            all_deviations.append(deviations.flatten())
            all_sigmas.append(sigmas.flatten())

        if not all_deviations:
            return {}

        all_deviations = torch.cat(all_deviations)
        all_sigmas = torch.cat(all_sigmas)
        z_scores = all_deviations / all_sigmas
        loss = self.forward()

        return {
            "loss": stat(loss.item(), VERBOSITY_STANDARD),
            "n": stat(len(all_deviations), VERBOSITY_DEBUG),
            "rms_delta": stat(
                torch.sqrt((all_deviations**2).mean()).item(), VERBOSITY_DETAILED
            ),
            "rms_z": stat(torch.sqrt((z_scores**2).mean()).item(), VERBOSITY_DETAILED),
            "mean_sigma": stat(all_sigmas.mean().item(), VERBOSITY_DEBUG),
        }
