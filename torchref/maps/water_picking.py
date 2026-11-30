"""Water oxygens picked from a model's sigma_A-weighted difference map.

:func:`pick_waters` returns the sites; :meth:`~torchref.model.model_ft.ModelFT.solvate`
adds them to a model. Both maps are computed from the work reflections only
(:class:`~torchref.maps.map.Map` with ``exclude_free``), so the free set stays unseen by
every decision and R_free remains a test of the waters. Stages, each counted in
:attr:`WaterPicks.counts`:

1. ``peaks``: grid maxima of the sigma-scaled mFo-DFc at or above ``cutoff``
   (:func:`~torchref.maps.peaks.local_maxima`).
2. ``clustered``: highest first, none within ``min_separation`` of a kept one, symmetry
   included.
3. ``placed``: moved to the image nearest the model; the nearest non-hydrogen atom
   (existing waters included) within ``model_distance``.
4. ``hbond``: a plausible hydrogen-bond partner among the model and the other placed
   sites (``hbond_rule``).
5. ``density``: 2mFo-DFc at the site at least ``min_two_m``.

The default thresholds are phenix.refine's ordered-solvent defaults.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from torchref.maps.map import Map
from torchref.maps.peaks import cluster_peaks, local_maxima, nearest_images
from torchref.refinement.model_error_estimation.sigma_a import SigmaAEstimate
from torchref.scaling.scaler import Scaler

__all__ = ["WaterPickingRules", "WaterPicks", "pick_waters"]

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
        Map grid points per ``d_min`` along each cell edge.
    """

    cutoff: float = 3.0
    min_separation: float = 1.8
    model_distance: Tuple[float, float] = (1.8, 6.0)
    hbond_distance: Tuple[float, float] = (1.8, 3.2)
    hbond_rule: str = "nearest"
    min_two_m: float = 1.0
    sampling: float = 4.0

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
    counts : dict of str to int
        Sites left after each stage, in order.
    """

    xyz: torch.Tensor
    height: torch.Tensor
    two_m: torch.Tensor
    counts: Dict[str, int] = field(default_factory=dict)


def pick_waters(
    model,
    data,
    rules: Optional[WaterPickingRules] = None,
    scaler: Optional[Scaler] = None,
    sigma_a: Optional[SigmaAEstimate] = None,
) -> WaterPicks:
    """Pick water oxygens from ``model``'s mFo-DFc map against ``data``.

    Parameters
    ----------
    model : ModelFT
        The model, its current waters included; it is not modified.
    data : ReflectionData
        Reflections with a free set; the free reflections enter neither map.
    rules : WaterPickingRules, optional
        Thresholds; defaults to :class:`WaterPickingRules`.
    scaler : Scaler, optional
        A scaler fitted to ``(data, model)``, e.g. a refinement's. Fitted here if None.
    sigma_a : SigmaAEstimate, optional
        The model-error estimate weighting the maps, e.g. a refinement's
        ``xray_target_work.sigma_a_estimate()``. Estimated here if None.

    Returns
    -------
    WaterPicks
    """
    rules = rules or WaterPickingRules()
    if scaler is None:
        scaler = Scaler(model, data)
        scaler.initialize()
        scaler.refine_lbfgs()
    if sigma_a is None:
        from torchref.refinement.targets.xray import create_xray_target

        target = create_xray_target(data=data, model=model, scaler=scaler, mode="ml")
        with torch.no_grad():
            sigma_a = target.sigma_a_estimate()
    difference, two_m = (
        _sigma_scaled_map(model, data, map_type, rules.sampling, scaler, sigma_a)
        for map_type in ("mFo-DFc", "2mFo-DFc")
    )

    cell, symmetry = data.cell, data.spacegroup
    orthogonalization = cell.fractional_matrix.to(difference)
    fractional, height = local_maxima(difference, rules.cutoff)
    sites = fractional @ orthogonalization.T
    counts = {"peaks": len(sites)}

    kept = cluster_peaks(sites, height, cell, symmetry, rules.min_separation)
    sites, height = sites[kept], height[kept]
    counts["clustered"] = len(sites)

    heavy = ~np.asarray(model.ctx.topology.atoms.is_hydrogen, dtype=bool)
    atoms_xyz = model.xyz().detach()[torch.as_tensor(heavy, device=model.xyz().device)]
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
        _hbond_mask(sites, atoms_xyz.to(sites), elements, cell, symmetry, rules),
        device=sites.device,
    )
    sites, height = sites[keep], height[keep]
    counts["hbond"] = len(sites)

    two_m_at_sites = _interpolate(two_m, sites @ cell.inv_fractional_matrix.to(sites).T)
    keep = two_m_at_sites >= rules.min_two_m
    counts["density"] = int(keep.sum())
    return WaterPicks(sites[keep], height[keep], two_m_at_sites[keep], counts)


def _sigma_scaled_map(model, data, map_type, sampling, scaler, sigma_a) -> torch.Tensor:
    """``map_type`` from the work reflections on a ``d_min / sampling`` grid, over its rms."""
    d_min = float(data.resolution.min())
    gridsize = data.spacegroup.suggest_grid_size(
        data.cell.compute_grid_size(d_min, oversampling=sampling)
    )
    density = Map(
        data,
        model,
        gridsize=gridsize,
        map_type=map_type,
        scaler=scaler,
        sigma_a=sigma_a,
        exclude_free=True,
    ).calculate()
    return density / density.std()


def _hbond_mask(sites, atoms_xyz, elements, cell, symmetry, rules) -> np.ndarray:
    """Boolean (n,) over ``sites``: a hydrogen-bond partner under ``rules.hbond_rule``.

    Partners are the model's non-hydrogen atoms and the other sites; a site's own
    identity image is not its partner.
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
        reference[torch.as_tensor(polar)],
        cell,
        symmetry,
        high,
        exclude_self=True,
    )
    return (nearest.distance >= low) & (nearest_polar.distance <= high)


def _interpolate(density: torch.Tensor, fractional: torch.Tensor) -> torch.Tensor:
    """Trilinear value of a periodic map at fractional positions, shape (n,)."""
    shape = torch.tensor(density.shape, device=density.device)
    grid = fractional * shape.to(fractional)
    base = torch.floor(grid)
    t = grid - base
    base = base.to(torch.long)  # dtype-ok: tensor indexing into a dense map
    value = torch.zeros(len(fractional), dtype=density.dtype, device=density.device)
    for corner in itertools.product((0, 1), repeat=3):
        offset = torch.tensor(corner, device=density.device)
        weight = torch.prod(torch.where(offset.bool(), t, 1 - t), dim=1)
        index = (base + offset) % shape
        value = value + weight * density[tuple(index.T)]
    return value
