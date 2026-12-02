"""Tests for Model.add_atoms and Model.remove_atoms: the atom set changed in place."""

import numpy as np
import pytest
import torch

from torchref.model import ModelFT

WATERS = {
    "name": ["O", "O"],
    "element": ["O", "O"],
    "chain": ["W", "W"],
    "resseq": [1, 2],
    "resname": ["HOH", "HOH"],
    "is_hetatm": [True, True],
}
WATER_XYZ = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


@pytest.fixture
def model(sample_structure_pair):
    """1DAW as deposited."""
    return ModelFT().load_cif(str(sample_structure_pair["model"]))


def test_add_atoms_keeps_the_model_and_its_values(model):
    """The model, its context and its engine's context are the same objects after the
    edit; existing atoms keep coordinates, B and occupancy, the new ones carry the
    values given and are isotropic, and restraints are dropped to be rebuilt."""
    ctx, n = model.ctx, model.n_atoms
    model.restraints
    xyz, b = model.xyz().detach().clone(), model.adp().detach().clone()
    occupancy = model.occupancy().detach().clone()

    assert model.add_atoms(WATERS, WATER_XYZ, b=25.0) is model
    assert model.ctx is ctx and model.fft.ctx is ctx
    assert model.n_atoms == n + 2 == len(model.xyz())
    torch.testing.assert_close(model.xyz().detach()[:n], xyz)
    torch.testing.assert_close(model.adp().detach()[:n], b)
    torch.testing.assert_close(
        model.occupancy().detach()[:n], occupancy, atol=1e-6, rtol=0
    )
    torch.testing.assert_close(model.xyz().detach()[n:], WATER_XYZ)
    assert model.adp().detach()[n:].tolist() == pytest.approx([25.0, 25.0])
    assert model.occupancy().detach()[n:].tolist() == pytest.approx(
        [1.0, 1.0], abs=1e-5
    )
    assert not model.aniso_flag[n:].any()
    assert ctx.restraints is None
    assert model.restraints.topology.n_atoms == n + 2


def test_refinable_sets_follow_the_atoms(model):
    """Atoms frozen by selection stay frozen through an addition and a removal, new
    atoms are refinable, and a parameter type frozen as a whole stays frozen."""
    model.freeze_selection("name CA", targets="xyz")
    model.freeze("adp")

    def frozen_is_ca():
        is_ca = model.ctx.topology.atoms.name == "CA"
        mask = model.xyz_mask.cpu().numpy()
        return (mask == ~is_ca).all() and int(model.xyz.refinable_mask.sum()) == int(
            mask.sum()
        )

    model.add_atoms(WATERS, WATER_XYZ, b=25.0)
    assert frozen_is_ca() and model.xyz_mask[-2:].all()
    assert int(model.adp.refinable_mask.sum()) == 0
    model.remove_atoms("resname HOH or resname LEU")
    assert frozen_is_ca()
    assert int(model.adp.refinable_mask.sum()) == 0
    model.unfreeze("adp")
    assert int(model.adp.refinable_mask.sum()) == model.n_atoms


def test_remove_atoms_takes_a_selection_or_a_mask(model):
    """A selection and the equivalent boolean mask remove the same atoms and leave the
    others with their values; matching nothing is a no-op, matching all is refused."""
    by_mask = model.copy()
    is_water = torch.as_tensor(model.ctx.topology.is_water)
    kept_xyz = model.xyz().detach()[~is_water]

    assert model.remove_atoms("resname HOH") is model
    by_mask.remove_atoms(is_water)
    assert model.n_atoms == by_mask.n_atoms == int((~is_water).sum())
    torch.testing.assert_close(model.xyz().detach(), kept_xyz)
    torch.testing.assert_close(by_mask.xyz().detach(), kept_xyz)

    n = model.n_atoms
    assert model.remove_atoms("resname HOH").n_atoms == n
    with pytest.raises(ValueError, match="every atom"):
        model.remove_atoms("all")
    with pytest.raises(ValueError, match="shape"):
        model.remove_atoms(np.zeros(3, dtype=bool))


def test_structure_factors_follow_the_atom_set(model, sample_structure_pair):
    """F_calc after removing the waters in place equals that of a model selected
    without them, so no per-atom cache survives the edit."""
    from torchref.io import ReflectionData

    data = ReflectionData().load_mtz(str(sample_structure_pair["reflections"]))
    with torch.no_grad():
        data.structure_factors(model)
        expected = data.structure_factors(model.select("not resname HOH"), cached=False)
        model.remove_atoms("resname HOH")
        torch.testing.assert_close(data.structure_factors(model), expected)


def test_added_atoms_get_the_contexts_hydrogen_policy(sample_structure_pair):
    """Under ``hydrogens="add"`` new waters arrive with their two hydrogens, at the
    oxygen's B; under ``"strip"`` a hydrogen passed in is dropped; and a removal
    generates nothing, even of the hydrogens it took away."""
    path = str(sample_structure_pair["model"])
    added = ModelFT(hydrogens="add").load_cif(path)
    n = added.n_atoms
    added.add_atoms(WATERS, WATER_XYZ, b=25.0)
    assert added.n_atoms == n + 6
    tail = added.ctx.topology.columns()
    assert tail["name"][n:].tolist() == ["O", "H1", "H2"] * 2
    assert added.adp().detach()[n:].tolist() == pytest.approx([25.0] * 6)
    added.remove_atoms("resname HOH and element H")
    assert not (
        added.ctx.topology.is_water & added.ctx.topology.atoms.is_hydrogen.numpy()
    ).any()

    stripped = ModelFT(hydrogens="strip").load_cif(path)
    n = stripped.n_atoms
    hydroxide = {**WATERS, "name": ["O", "H1"], "element": ["O", "H"], "resseq": [1, 1]}
    stripped.add_atoms(hydroxide, WATER_XYZ, b=25.0)
    assert stripped.n_atoms == n + 1


def test_atom_edits_refuse_collapsed_parametrizations(model):
    """With the coordinates collapsed onto rigid bodies there is no per-atom wrapper to
    rebuild from, so the edit is refused until they are restored."""
    model.use_rigid_xyz()
    with pytest.raises(RuntimeError, match="rigid"):
        model.add_atoms(WATERS, WATER_XYZ, b=25.0)
    with pytest.raises(RuntimeError, match="rigid"):
        model.remove_atoms("resname HOH")
    model.restore_xyz_from_rigid()
    assert model.remove_atoms("resname HOH") is model


def test_an_equal_count_swap_is_seen_by_state_keyed_on_the_topology(model):
    """Removing atoms and adding as many leaves the atom count but not the topology
    object, so a neighbour list built before the swap is rebuilt after it."""
    from torchref.refinement.targets.adp.locality import ADPLocalityTarget

    target = ADPLocalityTarget(model)
    target()
    before = model.ctx.topology
    n = model.n_atoms
    waters = model.ctx.topology.select("resname HOH").nonzero().flatten()[:3]
    identity = {
        key: np.asarray(value)[waters.cpu().numpy()]
        for key, value in model.ctx.topology.columns().items()
    }
    xyz, b = model.xyz().detach()[waters] + 5.0, model.adp().detach()[waters]
    mask = torch.zeros(n, dtype=torch.bool)
    mask[waters.cpu()] = True
    model.remove_atoms(mask)
    model.add_atoms(identity, xyz, b)
    assert model.n_atoms == n and model.ctx.topology is not before

    stale = target._neighbor_indices
    target()
    assert target._neighbor_key.matches(model.ctx.topology)
    assert target._neighbor_indices is not stale


def test_per_atom_buffers_follow_the_atom_set(model):
    """The lazily built per-atom buffers -- radii, atomic numbers, scattering
    parameters -- describe the present atoms after an edit, with nothing cleared by
    hand, and a copy keeps the buffers cloned for it."""
    n = model.n_atoms
    radii, z = model.get_vdw_radii(), model.Z
    model._build_parametrization()
    duplicate = model.copy()
    assert duplicate._A is not None and len(duplicate._A) == n

    model.add_atoms(WATERS, WATER_XYZ, b=25.0)
    assert len(model.get_vdw_radii()) == len(model.Z) == n + 2
    torch.testing.assert_close(model.get_vdw_radii()[:n], radii)
    assert model.Z[-2:].tolist() == [8, 8] and torch.equal(model.Z[:n], z)
    model._build_parametrization()
    assert len(model._A) == n + 2
    assert set(model.state_dict()["_A"].shape[:1]) == {n + 2}


def test_bond_pair_lists_follow_the_restraints(model):
    """The SIMU pair list is kept while the model's restraints are the object it was
    built from, and rebuilt over the new restraints once the atom set changed."""
    from torchref.refinement.targets.adp.similarity import ADPSimilarityTarget

    target = ADPSimilarityTarget(model)
    pairs = target._get_pair_indices()
    assert target._get_pair_indices() is pairs

    waters = model.ctx.topology.select("resname HOH")
    first = int(waters.nonzero()[0])
    model.remove_atoms("chain A and resseq 10")
    rebuilt = target._get_pair_indices()
    assert rebuilt is not pairs
    assert int(rebuilt.max()) < model.n_atoms and len(rebuilt) < len(pairs)
    assert first > int(model.ctx.topology.select("resname HOH").nonzero()[0])
    assert torch.isfinite(target())


def test_the_solvent_mask_follows_the_atom_set(model, sample_structure_pair):
    """A scaler's bulk-solvent term is recomputed over the present atoms after an
    edit: the mask is keyed on the atom set, so F_calc matches a scaler whose
    solvent was updated by hand."""
    from torchref.io import ReflectionData
    from torchref.scaling import Scaler

    data = ReflectionData().load_mtz(str(sample_structure_pair["reflections"]))
    scaler = Scaler(model, data)
    scaler.initialize()
    assert scaler.solvent.mask_is_current()

    model.remove_atoms("resname HOH")
    assert not scaler.solvent.mask_is_current()
    with torch.no_grad():
        keyed = scaler(data.structure_factors(model, cached=False))
        assert scaler.solvent.mask_is_current()
        scaler.update_solvent()
        by_hand = scaler(data.structure_factors(model, cached=False))
    torch.testing.assert_close(keyed, by_hand)
