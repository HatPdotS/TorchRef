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
    torch.testing.assert_close(model.xyz().detach()[n:], WATER_XYZ.to(model.device))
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
    """F_calc after removing the waters and the leucines in place equals that of a
    model selected without them: with rows gone from the middle of the model, no
    per-atom table of the old atom set can go unnoticed."""
    from torchref.io import ReflectionData

    data = ReflectionData().load_mtz(str(sample_structure_pair["reflections"]))
    gone = "resname HOH or resname LEU"
    with torch.no_grad():
        data.structure_factors(model)
        expected = data.structure_factors(model.select(f"not ({gone})"), cached=False)
        model.remove_atoms(gone)
        got = data.structure_factors(model)
    # Relative to the largest |F|: on MPS, float32 splat summation order is not
    # fixed, so two fresh F_calc evaluations differ by ~1e-4 absolute on |F| ~ 1e3.
    scale = float(expected.abs().max())
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4 * scale)


def test_an_atom_joining_a_residue_keeps_every_value_with_its_atom(model):
    """An atom added to a residue in the middle of the model lands inside it, and
    every other atom keeps its coordinates and B: the rows after the insertion shift
    by one, their values with them."""
    n = model.n_atoms
    xyz, b = model.xyz().detach().clone(), model.adp().detach().clone()
    extra = {
        "name": ["OX9"],
        "element": ["O"],
        "chain": ["A"],
        "resseq": [19],
        "resname": ["ARG"],
    }
    model.add_atoms(extra, torch.tensor([[1.0, 2.0, 3.0]]), b=25.0)

    names = model.ctx.topology.columns()["name"]
    (row,) = np.flatnonzero(names == "OX9")
    assert 0 < row < n
    others = torch.arange(n + 1) != row
    torch.testing.assert_close(model.xyz().detach()[others], xyz)
    torch.testing.assert_close(model.adp().detach()[others], b)
    assert model.xyz().detach()[row].tolist() == pytest.approx([1.0, 2.0, 3.0])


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


def _hydrogen_rows(model, residues):
    return model.get_selection_mask(f"element H and resseq {residues}")


def test_added_atoms_bring_back_no_hydrogens_of_other_residues(sample_structure_pair):
    """Under ``hydrogens="add"`` an addition completes the residues the new atoms are
    in: a water brings its own two hydrogens and an atom joining a stripped residue
    that residue's, while hydrogens removed anywhere else stay removed."""
    model = ModelFT(hydrogens="add").load_cif(str(sample_structure_pair["model"]))
    in_residue_19 = int(_hydrogen_rows(model, "19").sum())
    model.remove_atoms("element H and resseq 10:60")
    n = model.n_atoms

    model.add_atoms({k: v[:1] for k, v in WATERS.items()}, WATER_XYZ[:1], b=25.0)
    assert model.n_atoms == n + 3
    assert not _hydrogen_rows(model, "10:60").any()

    extra = {
        "name": ["OX9"],
        "element": ["O"],
        "chain": ["A"],
        "resseq": [19],
        "resname": ["ARG"],
    }
    model.add_atoms(extra, WATER_XYZ[1:], b=25.0)
    assert int(_hydrogen_rows(model, "19").sum()) == in_residue_19
    assert int(_hydrogen_rows(model, "10:60").sum()) == in_residue_19


def test_hydrogens_generated_on_anisotropic_parents_refine_an_isotropic_b(
    sample_structure_pair,
):
    """A generated hydrogen is isotropic on any parent, so its B is refinable through
    ``adp`` and never through ``u``; it is fixed when the parent's U is."""
    model = ModelFT(hydrogens="add").load_cif(str(sample_structure_pair["model"]))
    model.set_adp_mode("anisotropic")
    model.freeze_selection("resseq 20", targets="u")
    model.remove_atoms("element H and (resseq 19 or resseq 20)")
    assert model.aniso_flag[model.get_selection_mask("resseq 19:20")].all()
    resname = {}
    for row in model.ctx.topology.atoms.residue_of.unique().tolist():
        residue = model.ctx.topology.residues
        resname[int(residue.resseq[row])] = str(residue.resname[row])
    extra = {
        "name": ["OX9", "OX9"],
        "element": ["O", "O"],
        "chain": ["A", "A"],
        "resseq": [19, 20],
        "resname": [resname[19], resname[20]],
    }
    model.add_atoms(extra, WATER_XYZ, b=25.0)

    refined, held = _hydrogen_rows(model, "19"), _hydrogen_rows(model, "20")
    assert refined.any() and held.any()
    assert not model.aniso_flag[refined | held].any()
    assert model.adp_mask[refined].all() and not model.adp_mask[held].any()
    assert not model.u_mask[refined | held].any()
    assert torch.equal(model.adp.refinable_mask, model.adp_mask)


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


def test_a_neighbour_list_follows_an_equal_count_swap(model):
    """Removing three atoms and adding three leaves the atom count as it was and
    moves rows, so a list of neighbour rows built before the swap is wrong after
    it: the ADP locality loss is that of a target made over the edited model."""
    from torchref.refinement.targets.adp.locality import ADPLocalityTarget

    target = ADPLocalityTarget(model)
    target()
    n = model.n_atoms
    waters = model.ctx.topology.select("resname HOH").nonzero().flatten()[:3].cpu()
    identity = {
        key: np.asarray(value)[waters.numpy()]
        for key, value in model.ctx.topology.columns().items()
    }
    xyz, b = model.xyz().detach()[waters] + 5.0, model.adp().detach()[waters] * 3.0
    mask = torch.zeros(n, dtype=torch.bool)
    mask[waters] = True
    model.remove_atoms(mask)
    model.add_atoms(identity, xyz, b)
    assert model.n_atoms == n

    torch.testing.assert_close(target(), ADPLocalityTarget(model)())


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
    """After a residue is removed from the middle of the model, the SIMU and
    coordinate-similarity losses are those of targets made over the edited model:
    the pair list and the atom map they keep are rebuilt, not reused with rows that
    now name other atoms."""
    from torchref.refinement.targets.adp.similarity import ADPSimilarityTarget
    from torchref.refinement.targets.similarity import CoordinateSimilarityTarget

    light = model.copy()
    light.shake_coords(0.2)
    simu = ADPSimilarityTarget(model)
    similarity = CoordinateSimilarityTarget(model, light)
    simu(), similarity()

    model.remove_atoms("chain A and resseq 19")
    torch.testing.assert_close(simu(), ADPSimilarityTarget(model)())
    torch.testing.assert_close(similarity(), CoordinateSimilarityTarget(model, light)())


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
    scale = float(by_hand.abs().max())
    torch.testing.assert_close(keyed, by_hand, rtol=1e-4, atol=1e-4 * scale)
