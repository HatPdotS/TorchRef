"""Tests for the pickers of torchref.model.picking that need no reflection data."""

import pytest
import torch

from torchref.model import Model
from torchref.model.picking import WaterPickingRules, cluster_peaks, pick_waters
from torchref.symmetry import Cell, SpaceGroup

#: An oxygen and two carbons in a 30 Å P 1 cell, far enough apart to act alone.
SCENE = """\
CRYST1   30.000   30.000   30.000  90.00  90.00  90.00 P 1           1
ATOM      1  O   ALA A   1      10.000  10.000  10.000  1.00 20.00           O
ATOM      2  CB  ALA A   2      20.000  20.000  20.000  1.00 20.00           C
ATOM      3  CB  ALA A   3      10.000   4.500  10.000  1.00 20.00           C
END
"""
#: One difference-map peak per way a site can pass or fail a stage.
PEAKS = {
    "bonded": (12.8, 10.0, 10.0),  # 2.8 Å from the oxygen
    "no_density": (10.0, 10.0, 12.8),  # the same, absent from the density map
    "at_carbon": (22.7, 20.0, 20.0),  # 2.7 Å from a carbon, nothing polar near
    "carbon_nearer": (10.0, 7.0, 10.0),  # a carbon at 2.5 Å, the oxygen at 3.0 Å
    "too_close": (10.0, 11.2, 10.0),  # 1.2 Å from the oxygen
    "isolated": (25.0, 5.0, 25.0),  # more than 6 Å from every atom
}


def blobs(sites, n=60, edge=30.0, width=0.7):
    """Unit Gaussians of ``width`` Å at Cartesian ``sites`` on a periodic cubic grid."""
    axis = torch.arange(n) * edge / n
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1)
    total = torch.zeros(n, n, n)
    for site in sites:
        offset = grid - torch.tensor(site)
        offset = offset - edge * torch.round(offset / edge)
        total += torch.exp(-(offset**2).sum(-1) / (2 * width**2))
    return total


@pytest.mark.parametrize(
    "rule, counts, kept",
    [
        ("nearest", [6, 6, 4, 2, 1], ["bonded"]),
        ("polar", [6, 6, 4, 3, 2], ["bonded", "carbon_nearer"]),
    ],
)
def test_each_stage_drops_the_sites_it_should(tmp_path, rule, counts, kept):
    """Of six peaks, the two outside the model-distance window go at ``placed``, the
    one whose only neighbour is a carbon at ``hbond``, and the one without density at
    ``density``. A site with a carbon nearer than its oxygen passes the ``polar``
    rule and fails the ``nearest`` one. What is left sits on its peak."""
    path = tmp_path / "scene.pdb"
    path.write_text(SCENE)
    model = Model(device="cpu").load_pdb(str(path))
    difference = blobs(PEAKS.values())
    density = blobs(site for name, site in PEAKS.items() if name != "no_density")

    picks = pick_waters(model, difference, density, WaterPickingRules(hbond_rule=rule))
    assert list(picks.counts) == ["peaks", "clustered", "placed", "hbond", "density"]
    assert list(picks.counts.values()) == counts
    expected = torch.tensor([PEAKS[name] for name in kept])
    distance = torch.cdist(picks.xyz, expected)
    assert len(picks.xyz) == len(kept) and (distance.min(dim=0).values < 0.1).all()
    assert (picks.height >= 3.0).all() and (picks.two_m >= 1.0).all()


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


def test_a_pick_on_an_axis_carries_its_multiplicity(tmp_path):
    """A peak on a twofold axis is one site that two operations leave in place; a peak
    in a general position is left in place by the identity alone."""
    path = tmp_path / "axis.pdb"
    path.write_text(
        "CRYST1   30.000   30.000   30.000  90.00  90.00  90.00 P 1 2 1       2\n"
        "ATOM      1  O   ALA A   1       2.800  10.000   0.000  1.00 20.00"
        "           O\n"
        "END\n"
    )
    model = Model(device="cpu").load_pdb(str(path))
    # The general peak comes with its image under (-x, y, -z).
    density = blobs([(0.0, 10.0, 0.0), (5.6, 10.0, 0.0), (24.4, 10.0, 0.0)])
    picks = pick_waters(model, density, density)
    by_distance = picks.xyz[:, 0].abs().argsort()
    assert picks.multiplicity[by_distance].tolist() == [2, 1]
