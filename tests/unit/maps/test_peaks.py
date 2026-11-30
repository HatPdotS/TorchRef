"""Tests for the peak search and symmetry-aware site distances in torchref.maps.peaks."""

import numpy as np
import pytest
import torch

from torchref.maps.peaks import cluster_peaks, local_maxima, nearest_images
from torchref.symmetry import Cell, SpaceGroup


def periodic_gaussian(shape, centre, width):
    """A Gaussian blob on a periodic grid, centred at grid coordinates ``centre``."""
    axes = [torch.arange(n, dtype=torch.float32) for n in shape]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    offset = grid - torch.tensor(centre)
    size = torch.tensor(shape, dtype=torch.float32)
    offset = offset - size * torch.round(offset / size)
    return torch.exp(-(offset**2).sum(-1) / (2 * width**2))


@pytest.mark.parametrize("centre", [(10.3, 20.6, 5.45), (31.8, 0.2, 15.0)])
def test_local_maxima_refines_below_the_grid_step(centre):
    """A blob off the grid nodes, also across the periodic edge, is found once, placed
    within a tenth of a grid step and its height closer to the true 1 than the highest
    node's (the nearest node alone can be half a step off)."""
    shape = (32, 40, 24)
    density = periodic_gaussian(shape, centre, width=1.5)
    fractional, height = local_maxima(density, cutoff=0.5)
    assert len(fractional) == 1
    error = fractional[0] * torch.tensor(shape) - torch.tensor(centre)
    error = error - torch.tensor(shape) * torch.round(error / torch.tensor(shape))
    assert error.abs().max() < 0.1
    assert density.max() < height[0] <= 1.0 + 1e-6
    assert height[0] == pytest.approx(1.0, abs=0.03)


def test_local_maxima_respects_the_cutoff():
    """Maxima below the cutoff are not returned."""
    density = periodic_gaussian((24, 24, 24), (5.0, 5.0, 5.0), 1.5)
    density = density + 0.4 * periodic_gaussian((24, 24, 24), (17.0, 17.0, 17.0), 1.5)
    assert len(local_maxima(density, cutoff=0.3)[0]) == 2
    assert len(local_maxima(density, cutoff=0.5)[0]) == 1


@pytest.fixture
def monoclinic():
    """A P 1 21 1 crystal."""
    return Cell([20.0, 25.0, 30.0, 90.0, 100.0, 90.0]), SpaceGroup("P 1 21 1")


def symmetry_image(cell, spacegroup, xyz, operation, translation):
    """Cartesian image of ``xyz`` (n, 3) under one operation and lattice translation."""
    fractional = xyz @ cell.inv_fractional_matrix.to(xyz).T
    moved = spacegroup.expand_positions(fractional)[operation].to(xyz)
    return (moved + torch.tensor(translation).to(xyz)) @ cell.fractional_matrix.to(
        xyz
    ).T


def test_nearest_images_finds_a_symmetry_and_lattice_image(monoclinic):
    """A query that is a screw-axis image of a site near a reference atom, one cell
    away, is 0.8 Å from it, and its reported image sits next to the reference."""
    cell, spacegroup = monoclinic
    reference = torch.tensor([[3.0, 4.0, 5.0], [12.0, 15.0, 20.0]])
    near = reference[:1] + torch.tensor([[0.8, 0.0, 0.0]])
    query = symmetry_image(cell, spacegroup, near, 1, [1.0, 0.0, -1.0])
    nearest = nearest_images(query, reference, cell, spacegroup, radius=3.0)
    assert nearest.index[0] == 0
    assert nearest.distance[0] == pytest.approx(0.8, abs=1e-4)
    np.testing.assert_allclose(nearest.image[0], near[0].numpy(), atol=1e-4)


def test_nearest_images_reports_nothing_beyond_the_radius(monoclinic):
    """With no reference within the radius, the distance is inf and the index -1."""
    cell, spacegroup = monoclinic
    reference = torch.tensor([[3.0, 4.0, 5.0]])
    query = torch.tensor([[13.0, 4.0, 5.0]])
    nearest = nearest_images(query, reference, cell, spacegroup, radius=2.0)
    assert np.isinf(nearest.distance[0]) and nearest.index[0] == -1


def test_cluster_peaks_merges_symmetry_copies_and_near_neighbours(monoclinic):
    """Of a peak, its symmetry copy, a lower peak 1 Å away and one 3 Å away, the
    first and the 3 Å one remain."""
    cell, spacegroup = monoclinic
    first = torch.tensor([[5.0, 6.0, 7.0]])
    copy = symmetry_image(cell, spacegroup, first, 1, [0.0, 1.0, 0.0])
    xyz = torch.cat(
        [
            first,
            copy,
            first + torch.tensor([[1.0, 0, 0]]),
            first + torch.tensor([[0, 3.0, 0]]),
        ]
    )
    height = torch.tensor([5.0, 5.0, 4.0, 3.0])
    kept = cluster_peaks(xyz, height, cell, spacegroup, min_separation=1.8)
    assert len(kept) == 2
    assert 3 in kept.tolist()
    assert kept.tolist()[0] in (0, 1)
