"""Tests for the peak search and point values of torchref.base.fourier.peaks."""

import pytest
import torch

from torchref.base.fourier.peaks import interpolate_trilinear, local_maxima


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


def test_interpolation_reads_nodes_exactly_and_wraps():
    """At a grid node the value is the node's, one cell further along it is the same,
    and halfway between two nodes it is their mean."""
    density = torch.arange(4 * 5 * 6, dtype=torch.float32).reshape(4, 5, 6)
    node = torch.tensor([[1 / 4, 2 / 5, 3 / 6]])
    assert interpolate_trilinear(density, node)[0] == density[1, 2, 3]
    assert interpolate_trilinear(density, node + 1.0)[0] == density[1, 2, 3]
    across_the_edge = torch.tensor([[3.5 / 4, 0.0, 0.0]])
    expected = (density[3, 0, 0] + density[0, 0, 0]) / 2
    assert interpolate_trilinear(density, across_the_edge)[0] == expected
