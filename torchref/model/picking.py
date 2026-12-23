"""Sites picked for a model from its maps.

A picker reads maps somebody else computed and the model they belong to, and returns
sites; it changes nothing. :func:`pick_waters` picks water oxygens from a difference map
and a density map; :meth:`ModelFT.pick_waters
<torchref.model.model_ft.ModelFT.pick_waters>` computes the two maps from reflection
data, leaving the free reflections out, and :meth:`ModelFT.solvate
<torchref.model.model_ft.ModelFT.solvate>` adds the picked waters to the model.
Stages of the water pick, each counted in :attr:`WaterPicks.counts`:

1. ``peaks``: grid maxima of the difference map at or above ``cutoff``
   (:func:`~torchref.base.fourier.peaks.local_maxima`).
2. ``clustered``: highest first, none within ``min_separation`` of a kept one, symmetry
   included (:func:`cluster_peaks`).
3. ``placed``: moved to the image nearest the model; the nearest non-hydrogen atom
   (existing waters included) within ``model_distance``.
4. ``hbond``: a plausible hydrogen-bond partner among the model and the other placed
   sites (``hbond_rule``).
5. ``density``: the density map at the site at least ``min_two_m``.

Both maps are read in units of their own rms (sigma). The default thresholds are
phenix.refine's ordered-solvent defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import numpy as np
import torch

from torchref.base.fourier.peaks import interpolate_trilinear, local_maxima
from torchref.config import get_int_dtype
from torchref.topology.contacts import image_pairs, nearest_images, site_multiplicity

if TYPE_CHECKING:
    from torchref.model.model import Model
    from torchref.symmetry import Cell, Symmetry

__all__ = ["WaterPickingRules", "WaterPicks", "cluster_peaks", "pick_waters"]

POLAR_ELEMENTS = ("N", "O")


@dataclass(frozen=True)
class WaterPickingRules:
    """Thresholds of one water pick.

    Attributes
    ----------
    cutoff : float
        Lowest mFo-DFc peak, in units of the map's rms (sigma).
    min_separation : float
        Smallest distance in Å between two picked sites.
    model_distance : tuple of float
        Window in Å for the distance to the nearest non-hydrogen atom of the model.
    hbond_distance : tuple of float
        Window in Å for the hydrogen-bond partner.
    hbond_rule : str
        ``"nearest"``: the nearest non-hydrogen atom (model or another site) lies in
        ``hbond_distance`` and is not carbon, as phenix.refine requires.
        ``"polar"``: no atom closer than the window's lower bound and an N or O within it.
    min_two_m : float
        Lowest 2mFo-DFc at the site, in sigma.
    sampling : float
        Map grid points per ``d_min`` along each cell edge, for whoever computes the
        maps; :func:`pick_waters` takes them as they come.
    fill_free : bool
        Whether the 2mFo-DFc map carries ``D F_calc`` for the free reflections it
        leaves out (:class:`~torchref.maps.map.Map`'s ``fill_free``), again for
        whoever computes the maps.
    """

    cutoff: float = 3.0
    min_separation: float = 1.8
    model_distance: Tuple[float, float] = (1.8, 6.0)
    hbond_distance: Tuple[float, float] = (1.8, 3.2)
    hbond_rule: str = "nearest"
    min_two_m: float = 1.0
    sampling: float = 4.0
    fill_free: bool = False

    def __post_init__(self):
        if self.hbond_rule not in ("nearest", "polar"):
            raise ValueError(
                f"hbond_rule must be 'nearest' or 'polar', got {self.hbond_rule!r}"
            )


@dataclass(frozen=True)
class WaterPicks:
    """Picked water sites.

    Attributes
    ----------
    xyz : torch.Tensor
        Cartesian oxygen positions in Å, each the symmetry image nearest the model,
        shape (n, 3).
    height : torch.Tensor
        mFo-DFc peak height in sigma, shape (n,).
    two_m : torch.Tensor
        2mFo-DFc at the site in sigma, shape (n,).
    multiplicity : torch.Tensor
        Symmetry operations that leave the site in place, shape (n,): 1 for a general
        position, ``n`` on an ``n``-fold axis, where a full water has the occupancy
        ``1 / n`` (:func:`~torchref.topology.contacts.site_multiplicity`). A site
        near an axis is counted as on it and stays at its peak.
    counts : dict of str to int
        Sites left after each stage, in order.
    """

    xyz: torch.Tensor
    height: torch.Tensor
    two_m: torch.Tensor
    multiplicity: torch.Tensor
    counts: Dict[str, int] = field(default_factory=dict)


def pick_waters(
    model: "Model",
    difference_map: torch.Tensor,
    density_map: torch.Tensor,
    rules: Optional[WaterPickingRules] = None,
) -> WaterPicks:
    """Pick water oxygens for ``model`` from a difference map and a density map.

    Parameters
    ----------
    model : Model
        The model the maps were computed from, its current waters included. Sites
        are placed in its cell; it is not modified.
    difference_map : torch.Tensor
        mFo-DFc over the whole unit cell, shape (nx, ny, nz), on any scale.
    density_map : torch.Tensor
        2mFo-DFc over the whole unit cell, shape (mx, my, mz), on any scale and any
        grid.
    rules : WaterPickingRules, optional
        Thresholds; defaults to :class:`WaterPickingRules`.

    Returns
    -------
    WaterPicks
        On ``difference_map``'s device. Whether the free set has seen the picks is
        decided by the maps: compute both without it to keep R_free a test of them.
    """
    rules = rules or WaterPickingRules()
    difference = difference_map / difference_map.std()
    density = density_map / density_map.std()

    cell, symmetry = model.cell, model.spacegroup
    fractional, height = local_maxima(difference, rules.cutoff)
    sites = fractional @ cell.fractional_matrix.to(fractional).T
    counts = {"peaks": len(sites)}

    kept = cluster_peaks(sites, height, cell, symmetry, rules.min_separation)
    sites, height = sites[kept], height[kept]
    counts["clustered"] = len(sites)

    heavy = ~np.asarray(model.ctx.topology.atoms.is_hydrogen.cpu(), dtype=bool)
    atoms_xyz = (
        model.xyz().detach().to(sites)[torch.as_tensor(heavy, device=sites.device)]
    )
    elements = np.asarray(model.ctx.topology.atoms.element)[heavy]
    low, high = rules.model_distance
    nearest = nearest_images(sites, atoms_xyz, cell, symmetry, high)
    placed = torch.as_tensor(
        np.isfinite(nearest.distance) & (nearest.distance >= low), device=sites.device
    )
    sites = torch.as_tensor(nearest.image, dtype=sites.dtype, device=sites.device)[
        placed
    ]
    height = height[placed]
    counts["placed"] = len(sites)

    keep = torch.as_tensor(
        _hbond_mask(sites, atoms_xyz, elements, cell, symmetry, rules),
        device=sites.device,
    )
    sites, height = sites[keep], height[keep]
    counts["hbond"] = len(sites)

    two_m = interpolate_trilinear(
        density, sites @ cell.inv_fractional_matrix.to(sites).T
    )
    keep = two_m >= rules.min_two_m
    counts["density"] = int(keep.sum())
    sites = sites[keep]
    multiplicity = torch.as_tensor(
        site_multiplicity(sites, cell, symmetry),
        dtype=get_int_dtype(),
        device=sites.device,
    )
    return WaterPicks(sites, height[keep], two_m[keep], multiplicity, counts)


def cluster_peaks(
    xyz: torch.Tensor,
    height: torch.Tensor,
    cell: "Cell",
    symmetry: "Symmetry",
    min_separation: float,
) -> torch.Tensor:
    """Peaks kept highest first, none within ``min_separation`` of a kept one.

    Symmetry and lattice images count, so the copies a peak search over the whole
    unit cell returns for every symmetry-equivalent position collapse onto one.

    Parameters
    ----------
    xyz : torch.Tensor
        Cartesian peak positions in Å, shape (n, 3).
    height : torch.Tensor
        Peak heights, shape (n,).
    cell : Cell
        Unit cell.
    symmetry : Symmetry
        Symmetry operations of the crystal.
    min_separation : float
        Smallest distance in Å between two kept peaks.

    Returns
    -------
    torch.Tensor
        Indices of the kept peaks in descending height, shape (k,).
    """
    pairs = image_pairs(xyz, xyz, cell, symmetry, min_separation)
    distinct = pairs.query != pairs.reference
    neighbours = [[] for _ in range(len(xyz))]
    for i, j in zip(pairs.query[distinct], pairs.reference[distinct]):
        neighbours[i].append(j)
    kept = np.zeros(len(xyz), dtype=bool)
    order = torch.argsort(height, descending=True).cpu().numpy()
    for index in order:
        if not kept[neighbours[index]].any():
            kept[index] = True
    return torch.as_tensor(order[kept[order]], device=xyz.device)


def _hbond_mask(sites, atoms_xyz, elements, cell, symmetry, rules) -> np.ndarray:
    """Boolean (n,) over ``sites``: a hydrogen-bond partner under ``rules.hbond_rule``.

    Partners are the model's non-hydrogen atoms and the other sites; a site is not
    its own partner.
    """
    low, high = rules.hbond_distance
    reference = torch.cat([sites, atoms_xyz])
    reference_elements = np.concatenate([np.full(len(sites), "O"), elements])
    nearest = nearest_images(sites, reference, cell, symmetry, high, exclude_self=True)
    if rules.hbond_rule == "nearest":
        partner = reference_elements[np.maximum(nearest.index, 0)]
        return (nearest.distance >= low) & (nearest.distance <= high) & (partner != "C")
    # The sites lead both reference lists, which is what exclude_self relies on.
    polar = np.isin(reference_elements, POLAR_ELEMENTS)
    nearest_polar = nearest_images(
        sites,
        reference[torch.as_tensor(polar, device=reference.device)],
        cell,
        symmetry,
        high,
        exclude_self=True,
    )
    return (nearest.distance >= low) & (nearest_polar.distance <= high)
