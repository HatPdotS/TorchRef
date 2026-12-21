"""Peaks and point values of a periodic real-space map.

:func:`local_maxima` finds the grid maxima of a map above a cutoff and refines them
below the grid spacing; :func:`interpolate_trilinear` reads a map at arbitrary
fractional positions. Both treat the grid as one unit cell that wraps at its edges and
know nothing of symmetry: symmetry copies of a peak are all returned.
"""

import itertools
from typing import Tuple

import torch

from torchref.config import get_int_dtype

__all__ = ["interpolate_trilinear", "local_maxima"]


def local_maxima(
    density: torch.Tensor, cutoff: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Grid maxima of a periodic map at or above ``cutoff``, refined below the grid step.

    A grid point is a maximum when it is at least as high as its six face neighbours,
    the grid wrapping around at the cell edges. Position and height are then refined
    along each grid axis separately by the parabola through the point and its two
    neighbours on that axis, the shift clipped to half a step.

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
    shape = torch.tensor(density.shape, dtype=index.dtype, device=density.device)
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


def interpolate_trilinear(
    density: torch.Tensor, fractional: torch.Tensor
) -> torch.Tensor:
    """Trilinear value of a periodic map at fractional positions.

    Parameters
    ----------
    density : torch.Tensor
        Map over the whole unit cell, shape (nx, ny, nz).
    fractional : torch.Tensor
        Fractional positions, shape (n, 3); any value, wrapped into the cell.

    Returns
    -------
    torch.Tensor
        Map values in ``density``'s units and dtype, shape (n,).
    """
    shape = torch.tensor(density.shape, dtype=get_int_dtype(), device=density.device)
    grid = fractional.to(density) * shape.to(density.dtype)
    base = torch.floor(grid)
    t = grid - base
    base = base.to(get_int_dtype())
    value = torch.zeros(len(fractional), dtype=density.dtype, device=density.device)
    for corner in itertools.product((0, 1), repeat=3):
        offset = torch.tensor(corner, dtype=get_int_dtype(), device=density.device)
        weight = torch.prod(torch.where(offset.bool(), t, 1 - t), dim=1)
        index = (base + offset) % shape
        value = value + weight * density[tuple(index.T)]
    return value
