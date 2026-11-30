"""Peaks of a periodic map, and distances between sites across crystal symmetry.

:func:`local_maxima` finds the grid maxima of a map above a cutoff and refines them
below the grid spacing. :func:`image_pairs` lists every symmetry or lattice image of a
set of query sites that lies within a radius of a reference site; :func:`nearest_images`
reduces that to the nearest reference per query, and :func:`cluster_peaks` merges peaks
that are symmetry copies or near neighbours of a higher one. The images are generated
explicitly and searched with scipy's k-d tree, as the non-bonded pair search
(:func:`~torchref.topology.nonbonded.find_pairs_kdtree`) does.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch

from torchref.symmetry import Cell, Symmetry

__all__ = [
    "NearestImages",
    "cluster_peaks",
    "image_pairs",
    "local_maxima",
    "nearest_images",
]


def local_maxima(
    density: torch.Tensor, cutoff: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Grid maxima of a periodic map at or above ``cutoff``, refined below the grid step.

    A grid point is a maximum when it is at least as high as its six face neighbours,
    the grid wrapping around at the cell edges. Position and height are then refined
    along each grid axis separately by the parabola through the point and its two
    neighbours on that axis, the shift clipped to half a step. Every maximum in the cell
    is returned, symmetry copies included; :func:`cluster_peaks` merges them.

    Parameters
    ----------
    density : torch.Tensor
        Map over the whole unit cell, shape (nx, ny, nz).
    cutoff : float
        Lowest grid value a maximum may have, in the map's units.

    Returns
    -------
    fractional : torch.Tensor
        Fractional peak positions in ``[0, 1)`` up to the refinement shift, shape (n, 3).
    height : torch.Tensor
        Refined peak heights, shape (n,).
    """
    is_peak = density >= cutoff
    for axis in range(3):
        for step in (1, -1):
            is_peak &= density >= torch.roll(density, step, axis)
    index = torch.nonzero(is_peak)
    shape = torch.tensor(density.shape, device=density.device)
    centre = density[tuple(index.T)]
    shift = torch.zeros(index.shape, dtype=density.dtype, device=density.device)
    height = centre.clone()
    for axis in range(3):
        step = torch.zeros(3, dtype=index.dtype, device=index.device)
        step[axis] = 1
        below = density[tuple(((index - step) % shape).T)]
        above = density[tuple(((index + step) % shape).T)]
        slope = (above - below) / 2
        curvature = (above + below) / 2 - centre
        concave = curvature < 0
        vertex = -slope / torch.where(
            concave, 2 * curvature, -torch.ones_like(curvature)
        )
        axis_shift = torch.where(
            concave, vertex.clamp(-0.5, 0.5), torch.zeros_like(vertex)
        )
        shift[:, axis] = axis_shift
        height = height + slope * axis_shift + curvature * axis_shift**2
    fractional = (index.to(density.dtype) + shift) / shape.to(density.dtype)
    return fractional, height


def _query_images(
    query_fractional: np.ndarray,
    symmetry: Symmetry,
    low: np.ndarray,
    high: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Images of fractional sites, over all operations and lattice translations, in a box.

    Parameters
    ----------
    query_fractional : np.ndarray
        Fractional sites, shape (n, 3).
    symmetry : Symmetry
        The operations.
    low, high : np.ndarray
        Fractional corners of the box, shape (3,).

    Returns
    -------
    images : np.ndarray
        Fractional image positions inside the box, shape (E, 3).
    source : np.ndarray
        Index of the query each image belongs to, shape (E,).
    """
    matrices = symmetry.matrices.detach().cpu().numpy().astype(np.float64)
    translations = symmetry.translations.detach().cpu().numpy().astype(np.float64)
    offsets = np.array(
        list(
            itertools.product(
                *[
                    range(int(np.floor(lo)), int(np.floor(hi)) + 1)
                    for lo, hi in zip(low, high)
                ]
            )
        ),
        dtype=np.float64,
    )
    images, source = [], []
    # One operation at a time: all of them at once is n_ops x n x n_offsets positions.
    for rotation, translation in zip(matrices, translations):
        moved = query_fractional @ rotation.T + translation
        shifted = (moved - np.floor(moved))[:, None, :] + offsets[None]
        inside = np.all((shifted >= low) & (shifted <= high), axis=-1)
        images.append(shifted[inside])
        source.append(np.nonzero(inside)[0])
    return np.concatenate(images), np.concatenate(source)


def image_pairs(
    query: torch.Tensor,
    reference: torch.Tensor,
    cell: Cell,
    symmetry: Symmetry,
    radius: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every image of a query site within ``radius`` of a reference site.

    Images run over all symmetry operations and lattice translations, so a query and a
    reference anywhere in the crystal are paired whenever any copy of the query lies
    within ``radius`` of the reference as given. A query paired with itself through the
    identity is included (distance 0); callers drop it where it is not wanted.

    Parameters
    ----------
    query : torch.Tensor
        Cartesian query sites in Å, shape (n, 3).
    reference : torch.Tensor
        Cartesian reference sites in Å, shape (m, 3), at the positions to measure
        against (they are not moved).
    cell : Cell
        Unit cell.
    symmetry : Symmetry
        Symmetry operations of the crystal.
    radius : float
        Distance cutoff in Å, inclusive.

    Returns
    -------
    query_index, reference_index : np.ndarray
        Paired indices, shape (p,) each.
    distance : np.ndarray
        Distances in Å, shape (p,).
    image : np.ndarray
        Cartesian position of the query image in each pair, shape (p, 3).
    """
    from scipy.spatial import cKDTree

    orthogonalization = cell.fractional_matrix.detach().cpu().numpy().astype(np.float64)
    fractionalization = (
        cell.inv_fractional_matrix.detach().cpu().numpy().astype(np.float64)
    )
    query_xyz = query.detach().cpu().numpy().astype(np.float64).reshape(-1, 3)
    reference_xyz = reference.detach().cpu().numpy().astype(np.float64).reshape(-1, 3)
    empty = np.zeros(0, dtype=np.int64)
    if len(query_xyz) == 0 or len(reference_xyz) == 0:
        return empty, empty, np.zeros(0), np.zeros((0, 3))

    # A fractional coordinate changes by at most |row i of the fractionalization| per Å.
    reach = radius * np.linalg.norm(fractionalization, axis=1)
    reference_fractional = reference_xyz @ fractionalization.T
    low = reference_fractional.min(axis=0) - reach
    high = reference_fractional.max(axis=0) + reach
    images, source = _query_images(query_xyz @ fractionalization.T, symmetry, low, high)
    image_xyz = images @ orthogonalization.T
    found = cKDTree(image_xyz).sparse_distance_matrix(
        cKDTree(reference_xyz), radius, output_type="ndarray"
    )
    return source[found["i"]], found["j"], found["v"], image_xyz[found["i"]]


@dataclass(frozen=True)
class NearestImages:
    """For each query site, the reference site nearest any of its images.

    Attributes
    ----------
    distance : np.ndarray
        Distance in Å, shape (n,); ``inf`` where no reference lies within the radius.
    index : np.ndarray
        Index of the nearest reference, shape (n,); -1 where there is none.
    image : np.ndarray
        Cartesian position of the query image nearest that reference, shape (n, 3);
        the query itself where there is none.
    """

    distance: np.ndarray
    index: np.ndarray
    image: np.ndarray


def nearest_images(
    query: torch.Tensor,
    reference: torch.Tensor,
    cell: Cell,
    symmetry: Symmetry,
    radius: float,
    exclude_self: bool = False,
) -> NearestImages:
    """The nearest reference site to each query over all its images (see :func:`image_pairs`).

    Parameters
    ----------
    query, reference, cell, symmetry, radius
        As in :func:`image_pairs`.
    exclude_self : bool, optional
        The queries are also the first ``n`` references, and each query's identity image
        must not count as its own neighbour. Its other symmetry images still do, so a
        site close to its own copy on a symmetry axis is seen as crowded.

    Returns
    -------
    NearestImages
    """
    query_index, reference_index, distance, image = image_pairs(
        query, reference, cell, symmetry, radius
    )
    if exclude_self:
        keep = ~((query_index == reference_index) & (distance < 1e-3))
        query_index, reference_index = query_index[keep], reference_index[keep]
        distance, image = distance[keep], image[keep]
    n = len(query)
    nearest_distance = np.full(n, np.inf)
    nearest_index = np.full(n, -1, dtype=np.int64)
    nearest_image = (
        query.detach().cpu().numpy().astype(np.float64).reshape(-1, 3).copy()
    )
    order = np.argsort(-distance)  # nearest written last, so it wins
    nearest_distance[query_index[order]] = distance[order]
    nearest_index[query_index[order]] = reference_index[order]
    nearest_image[query_index[order]] = image[order]
    return NearestImages(nearest_distance, nearest_index, nearest_image)


def cluster_peaks(
    xyz: torch.Tensor,
    height: torch.Tensor,
    cell: Cell,
    symmetry: Symmetry,
    min_separation: float,
) -> torch.Tensor:
    """Peaks kept highest first, none within ``min_separation`` of a kept one.

    Symmetry and lattice images count, so the copies :func:`local_maxima` returns for
    every symmetry-equivalent position collapse onto one.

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
    query_index, reference_index, _, _ = image_pairs(
        xyz, xyz, cell, symmetry, min_separation
    )
    distinct = query_index != reference_index
    neighbours = [[] for _ in range(len(xyz))]
    for i, j in zip(query_index[distinct], reference_index[distinct]):
        neighbours[i].append(j)
    kept = np.zeros(len(xyz), dtype=bool)
    order = torch.argsort(height, descending=True).cpu().numpy()
    for index in order:
        if not kept[neighbours[index]].any():
            kept[index] = True
    return torch.as_tensor(order[kept[order]], device=xyz.device)
