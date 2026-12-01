"""Tests for the pickers of torchref.model.picking that need no reflection data."""

import pytest
import torch

from torchref.model.picking import WaterPickingRules, cluster_peaks
from torchref.symmetry import Cell, SpaceGroup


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


def test_rules_reject_an_unknown_hbond_rule():
    """Only the two documented hydrogen-bond rules are accepted."""
    with pytest.raises(ValueError, match="hbond_rule"):
        WaterPickingRules(hbond_rule="closest")
