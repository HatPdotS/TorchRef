"""Contacts between two sets of sites across crystal symmetry.

:func:`image_pairs` lists every symmetry or lattice image of a query site that lies
within a radius of a reference site, and :func:`nearest_images` reduces that to the
nearest reference per query; :func:`site_multiplicity` counts the images of a site that
are the site itself. The non-bonded search (:mod:`torchref.topology.nonbonded`)
pairs a model with its own images; this pairs two different sets -- map peaks against
atoms, picked sites against deposited ones -- with the same images: the operations and
lattice offsets come from :func:`~torchref.topology.nonbonded.prefilter_symop_offsets`,
the positions from
:func:`~torchref.base.coordinates.symmetry_images.symmetry_image_positions`, and the
search is scipy's k-d tree, as in :func:`~torchref.topology.nonbonded.find_pairs_kdtree`.

The search runs on the CPU and returns NumPy arrays, whatever device the sites are on.
"""

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from torchref.base.coordinates.symmetry_images import symmetry_image_positions
from torchref.config import get_float_dtype
from torchref.topology.nonbonded import (
    SPECIAL_POSITION_CUTOFF,
    images_within_reach,
    prefilter_symop_offsets,
)

if TYPE_CHECKING:
    from torchref.symmetry import Cell, Symmetry

__all__ = [
    "ImagePairs",
    "NearestImages",
    "image_pairs",
    "nearest_images",
    "site_multiplicity",
]

#: Image positions formed at once. The operations and offsets that can reach are
#: taken in chunks of this many positions, so a full cell of sites in a high-symmetry
#: group does not hold every image of every site at the same time.
_IMAGES_PER_CHUNK = 2_000_000


class ImagePairs(NamedTuple):
    """Query images within a radius of a reference site, one entry per pair.

    Attributes
    ----------
    query, reference : numpy.ndarray
        Paired indices, shape ``(p,)`` each.
    distance : numpy.ndarray
        Distances in Å, shape ``(p,)``.
    image : numpy.ndarray
        Cartesian position in Å of the query image in each pair, shape ``(p, 3)``.
    identity : numpy.ndarray
        True where the image is the query itself, under the identity operation and
        no lattice translation, shape ``(p,)``.
    """

    query: np.ndarray
    reference: np.ndarray
    distance: np.ndarray
    image: np.ndarray
    identity: np.ndarray


class NearestImages(NamedTuple):
    """For each query site, the reference site nearest any of its images.

    Attributes
    ----------
    distance : numpy.ndarray
        Distance in Å, shape ``(n,)``; ``inf`` where no reference lies within the
        radius.
    index : numpy.ndarray
        Index of the nearest reference, shape ``(n,)``; -1 where there is none.
    image : numpy.ndarray
        Cartesian position in Å of the query image nearest that reference, shape
        ``(n, 3)``; the query itself where there is none.
    """

    distance: np.ndarray
    index: np.ndarray
    image: np.ndarray


def image_pairs(
    query: torch.Tensor,
    reference: torch.Tensor,
    cell: "Cell",
    symmetry: "Symmetry",
    radius: float,
) -> ImagePairs:
    """Every image of a query site within ``radius`` of a reference site.

    Images run over all symmetry operations and lattice translations, so a query and
    a reference anywhere in the crystal are paired whenever any copy of the query
    lies within ``radius`` of the reference as given. A query that is also a
    reference is paired with itself through the identity (distance 0, flagged in
    :attr:`ImagePairs.identity`); callers drop that pair where it is not wanted.

    Parameters
    ----------
    query : torch.Tensor
        Cartesian query sites in Å, shape ``(n, 3)``.
    reference : torch.Tensor
        Cartesian reference sites in Å, shape ``(m, 3)``, at the positions to measure
        against (they are not moved).
    cell : Cell
        Unit cell.
    symmetry : Symmetry
        Symmetry operations of the crystal.
    radius : float
        Distance cutoff in Å, inclusive.

    Returns
    -------
    ImagePairs
        In no particular order.
    """
    from scipy.spatial import cKDTree

    fdtype = get_float_dtype()
    query = query.detach().to(fdtype).reshape(-1, 3)
    reference = reference.detach().to(device=query.device, dtype=fdtype).reshape(-1, 3)
    n = len(query)
    if n == 0 or len(reference) == 0:
        none = np.zeros(0, dtype=np.int64)
        return ImagePairs(
            none, none, np.zeros(0), np.zeros((0, 3)), np.zeros(0, dtype=bool)
        )

    device = query.device
    with torch.no_grad():
        # A query image near a reference is an image of the union near the union, so
        # the model-against-itself prefilter over both sets misses no combination.
        ops, offsets = prefilter_symop_offsets(
            cell, symmetry, torch.cat([query, reference]), radius
        )
        is_identity = ((ops == 0) & (offsets == 0).all(dim=1)).cpu().numpy()
        tables = (
            symmetry.matrices.to(device=device, dtype=fdtype),
            symmetry.translations.to(device=device, dtype=fdtype),
            cell.fractional_matrix.to(device=device, dtype=fdtype),
            cell.inv_fractional_matrix.to(device=device, dtype=fdtype),
        )
        tree = cKDTree(reference.cpu().numpy())
        step = max(1, _IMAGES_PER_CHUNK // n)
        found = []
        for start in range(0, len(ops), step):
            chunk_ops = ops[start : start + step]
            images = symmetry_image_positions(
                query[:, None, :], chunk_ops, offsets[start : start + step], *tables
            ).reshape(-1, 3)
            entry = torch.nonzero(images_within_reach(images, reference, radius))
            entry = entry.squeeze(-1)
            if entry.numel() == 0:
                continue
            positions = images[entry].cpu().numpy()
            hits = cKDTree(positions).sparse_distance_matrix(
                tree, radius, output_type="ndarray"
            )
            entry = entry.cpu().numpy()[hits["i"]]
            combo = start + entry % len(chunk_ops)
            found.append(
                (
                    entry // len(chunk_ops),
                    hits["j"],
                    hits["v"],
                    positions[hits["i"]],
                    is_identity[combo],
                )
            )
    if not found:
        return image_pairs(query[:0], reference, cell, symmetry, radius)
    return ImagePairs(*(np.concatenate(column) for column in zip(*found)))


def nearest_images(
    query: torch.Tensor,
    reference: torch.Tensor,
    cell: "Cell",
    symmetry: "Symmetry",
    radius: float,
    exclude_self: bool = False,
) -> NearestImages:
    """The nearest reference site to each query over all its images.

    Parameters
    ----------
    query, reference, cell, symmetry, radius
        As in :func:`image_pairs`.
    exclude_self : bool, optional
        The queries are also the first ``n`` references, and a query is not its own
        neighbour: neither through the identity nor through an image closer than
        :data:`~torchref.topology.nonbonded.SPECIAL_POSITION_CUTOFF`, which is the
        site itself on a special position, as in the non-bonded search. A farther
        image of its own still counts, so a site near a symmetry axis but not on it
        is seen as crowded.

    Returns
    -------
    NearestImages
    """
    pairs = image_pairs(query, reference, cell, symmetry, radius)
    query_index, reference_index, distance, image, identity = pairs
    if exclude_self:
        itself = identity | (distance < SPECIAL_POSITION_CUTOFF)
        keep = ~(itself & (query_index == reference_index))
        query_index, reference_index = query_index[keep], reference_index[keep]
        distance, image = distance[keep], image[keep]
    n = len(query)
    nearest_distance = np.full(n, np.inf)
    nearest_index = np.full(n, -1, dtype=np.int64)
    nearest_image = query.detach().cpu().numpy().reshape(-1, 3).copy()
    order = np.argsort(-distance)  # nearest written last, so it wins
    nearest_distance[query_index[order]] = distance[order]
    nearest_index[query_index[order]] = reference_index[order]
    nearest_image[query_index[order]] = image[order]
    return NearestImages(nearest_distance, nearest_index, nearest_image)


def site_multiplicity(
    xyz: torch.Tensor, cell: "Cell", symmetry: "Symmetry"
) -> np.ndarray:
    """Number of symmetry operations that leave each site where it is.

    Operations are counted with every lattice translation, the identity included, when
    they move the site by less than
    :data:`~torchref.topology.nonbonded.SPECIAL_POSITION_CUTOFF`: 1 for a general
    position, ``n`` on an ``n``-fold axis. Structure factors sum over all operations,
    so an atom that fills the site carries the occupancy ``1 / multiplicity``.

    Parameters
    ----------
    xyz : torch.Tensor
        Cartesian sites in Å, shape ``(n, 3)``.
    cell : Cell
        Unit cell.
    symmetry : Symmetry
        Symmetry operations of the crystal.

    Returns
    -------
    numpy.ndarray
        Integer counts, shape ``(n,)``.
    """
    pairs = image_pairs(xyz, xyz, cell, symmetry, SPECIAL_POSITION_CUTOFF)
    itself = (pairs.query == pairs.reference) & (
        pairs.identity | (pairs.distance < SPECIAL_POSITION_CUTOFF)
    )
    return np.bincount(pairs.query[itself], minlength=len(xyz))
