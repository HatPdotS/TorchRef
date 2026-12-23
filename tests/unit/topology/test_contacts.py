"""Tests for the symmetry-aware site distances in torchref.topology.contacts."""

import itertools

import numpy as np
import pytest
import torch

from torchref.symmetry import Cell, SpaceGroup
from torchref.topology.contacts import image_pairs, nearest_images, site_multiplicity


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


def test_image_pairs_match_a_search_over_every_image(monoclinic):
    """Against explicit images over all operations and three cells each way, the same
    pairs come back at the same distances, the unmoved images flagged; the five
    queries that are also references pair with themselves through one."""
    cell, spacegroup = monoclinic
    generator = torch.Generator().manual_seed(0)
    box = torch.tensor([20.0, 25.0, 30.0])
    query = torch.rand(40, 3, generator=generator) * box
    reference = torch.cat([query[:5], torch.rand(30, 3, generator=generator) * box])
    radius = 4.0
    pairs = image_pairs(query, reference, cell, spacegroup, radius)

    expected = {}
    n_ops = len(spacegroup.matrices)
    for operation in range(n_ops):
        for shift in itertools.product(range(-3, 4), repeat=3):
            image = symmetry_image(cell, spacegroup, query, operation, list(shift))
            distance = torch.cdist(image.double(), reference.double())
            for q, r in torch.nonzero(distance <= radius).tolist():
                expected[(q, r, round(float(distance[q, r]), 3))] = (
                    operation == 0 and shift == (0, 0, 0)
                )
    found = {
        (int(q), int(r), round(float(d), 3)): bool(identity)
        for q, r, d, identity in zip(
            pairs.query, pairs.reference, pairs.distance, pairs.identity
        )
    }
    assert found == expected
    assert sum(flag and q == r for (q, r, _), flag in found.items()) == 5


def test_a_site_on_a_special_position_is_not_its_own_neighbour():
    """On a twofold axis a site coincides with its own image: with ``exclude_self``
    that image is the site, not a neighbour, while a real neighbour still counts and
    a site 1 Å off the axis sees its copy 2 Å away."""
    cell, spacegroup = Cell([20.0, 25.0, 30.0, 90.0, 90.0, 90.0]), SpaceGroup("P 2")
    on_axis = torch.tensor([[0.0, 6.0, 0.0]])
    off_axis = torch.tensor([[11.0, 12.0, 15.0]])
    neighbour = torch.tensor([[2.5, 6.0, 0.0]])
    sites = torch.cat([on_axis, off_axis])
    nearest = nearest_images(
        sites, torch.cat([sites, neighbour]), cell, spacegroup, 3.0, exclude_self=True
    )
    assert nearest.index[0] == 2
    assert nearest.distance[0] == pytest.approx(2.5, abs=1e-4)
    assert nearest.index[1] == 1
    assert nearest.distance[1] == pytest.approx(2.0, abs=1e-4)


@pytest.mark.parametrize(
    "spacegroup, site, expected",
    [
        ("P 4 3 2", (0.0, 0.0, 0.0), 24),
        ("P 4 3 2", (0.0, 0.0, 9.0), 4),
        ("P 4 3 2", (7.0, 7.0, 7.0), 3),
        ("P 4 3 2", (40.0, 20.0, 49.0), 2),  # on an axis through the cell's middle
        ("P 4 3 2", (3.0, 8.0, 14.0), 1),
        ("C 1 2 1", (0.0, 9.0, 0.0), 2),
        ("C 1 2 1", (0.3, 9.0, 0.0), 2),  # 0.6 Å from its own image
        ("C 1 2 1", (0.5, 9.0, 0.0), 1),  # 1.0 Å from its own image
    ],
)
def test_site_multiplicity_counts_the_operations_that_fix_a_site(
    spacegroup, site, expected
):
    """The count is the order of the site symmetry: the axis through the site, with
    the cell translation that brings the image back. Centring adds nothing to it, and
    a site is on an axis when its image lies within the special-position cutoff."""
    cell = Cell([40.0, 40.0, 40.0, 90.0, 90.0, 90.0])
    count = site_multiplicity(torch.tensor([site]), cell, SpaceGroup(spacegroup))
    assert count.tolist() == [expected]


@pytest.mark.parametrize("name", ["1DAW", "3A5V", "3GR5", "3K7M", "7L84"])
def test_deposited_special_positions_carry_the_reciprocal_occupancy(name, pdb_dir):
    """In deposited models every atom on a special position has occupancy
    1 / multiplicity, the convention the multiplicity is for."""
    from torchref.model import Model

    model = Model(device="cpu").load_pdb(str(pdb_dir / f"{name}.pdb"))
    count = site_multiplicity(model.xyz().detach(), model.cell, model.spacegroup)
    special = count > 1
    assert special.any()
    occupancy = model.occupancy().detach().numpy()[special]
    np.testing.assert_allclose(occupancy, 1 / count[special], atol=1e-3)
