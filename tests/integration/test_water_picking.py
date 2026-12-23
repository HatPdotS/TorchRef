"""Water picking on a deposited structure: ModelFT.pick_waters and solvate on 1DAW."""

import numpy as np
import pytest
import torch

from torchref.io import ReflectionData
from torchref.model import ModelFT, WaterPickingRules
from torchref.scaling import Scaler
from torchref.topology.contacts import nearest_images, site_multiplicity


@pytest.fixture(scope="module")
def stripped(sample_structure_pair):
    """1DAW without its waters, the deposited water sites, the data and a scaler."""
    model = ModelFT().load_cif(str(sample_structure_pair["model"]))
    data = ReflectionData().load_mtz(str(sample_structure_pair["reflections"]))
    deposited = model.xyz().detach()[torch.as_tensor(model.ctx.topology.is_water)]
    model.remove_atoms("resname HOH")
    scaler = Scaler(model, data)
    scaler.initialize()
    scaler.refine_lbfgs()
    return model, deposited, data, scaler


@pytest.fixture(scope="module")
def solvated(stripped):
    """A copy of the stripped model after ``solvate``."""
    protein, _, data, scaler = stripped
    return protein.copy().solvate(data, scaler=scaler)


def _f000(model):
    """Electrons of the model in the unit cell."""
    hkl = torch.zeros((1, 3), dtype=torch.int32, device=model.device)
    with torch.no_grad():
        return float(model(hkl).real)


@pytest.mark.integration
def test_solvate_adds_waters_in_place(stripped, solvated):
    """The new atoms are single-oxygen HOH in a chain of their own, appended after the
    original atoms, which keep their positions, at the mean B of the atoms already
    there and full occupancy, shared among the operations that leave a site on an axis
    in place; the model it was copied from is unchanged, and the
    solvated one computes structure factors for all its atoms."""
    protein, _, data, _ = stripped
    n = protein.n_atoms
    assert solvated.n_atoms > n
    identity = solvated.ctx.topology.columns()
    assert (identity["resname"][n:] == "HOH").all()
    assert (identity["element"][n:] == "O").all()
    assert len(set(identity["chain"][n:])) == 1
    assert identity["chain"][n] not in set(identity["chain"][:n])
    torch.testing.assert_close(solvated.xyz()[:n].detach(), protein.xyz().detach())
    mean_b = protein.adp().detach().mean()
    torch.testing.assert_close(
        solvated.adp().detach()[n:], mean_b.expand(solvated.n_atoms - n)
    )
    multiplicity = site_multiplicity(
        solvated.xyz().detach()[n:], solvated.cell, solvated.spacegroup
    )
    torch.testing.assert_close(
        solvated.occupancy().detach()[n:],
        (1 / torch.as_tensor(multiplicity)).to(mean_b),
    )
    assert len(protein.xyz()) == n
    with torch.no_grad():
        with_waters = data.structure_factors(solvated, cached=False)
        without = data.structure_factors(protein, cached=False)
    assert not torch.allclose(with_waters, without)


@pytest.mark.integration
def test_solvate_rediscovers_deposited_waters(stripped, solvated):
    """Nearly every picked water sits within 1 Å of a deposited one, and a large part
    of the deposited waters are found again (1DAW at 2.05 Å: 95 % and 46 %)."""
    protein, deposited, data, _ = stripped
    new = solvated.xyz().detach()[protein.n_atoms :]
    at_deposited = nearest_images(new, deposited, data.cell, data.spacegroup, 1.0)
    recovered = nearest_images(deposited, new, data.cell, data.spacegroup, 1.0)
    assert np.isfinite(at_deposited.distance).mean() > 0.85
    assert np.isfinite(recovered.distance).mean() > 0.35


@pytest.mark.integration
@pytest.mark.parametrize("name, resseq", [("1DAW", 392), ("3GR5", 224)])
def test_a_repicked_axis_water_scatters_like_the_deposited_one(
    name, resseq, pdb_dir, mtz_dir
):
    """A water on a twofold axis (C2, P 65 2 2) taken out and picked again returns to
    the axis with the deposited occupancy of 0.5, so the unit cell holds as many
    electrons for it as before."""
    data = ReflectionData().load_mtz(str(mtz_dir / f"{name}.mtz"))
    model = ModelFT(max_res=float(data.resolution.min()))
    model.load_pdb(str(pdb_dir / f"{name}.pdb"))
    water = f"resname HOH and resseq {resseq}"
    site = model.xyz().detach()[model.get_selection_mask(water)]
    f_000 = _f000(model)
    model.remove_atoms(water)
    without = _f000(model)
    n = model.n_atoms
    model.solvate(data)

    picked = nearest_images(
        model.xyz().detach()[n:], site, model.cell, model.spacegroup, 0.5
    )
    (row,) = np.nonzero(np.isfinite(picked.distance))[0]
    assert float(model.occupancy().detach()[n + row]) == pytest.approx(0.5, abs=1e-3)
    others = np.arange(model.n_atoms) >= n
    others[n + row] = False
    model.remove_atoms(others)
    assert _f000(model) - without == pytest.approx(f_000 - without, rel=0.02)


@pytest.mark.integration
def test_higher_cutoff_picks_fewer_waters(stripped):
    """A higher peak cutoff picks fewer waters, all above it, and no stage adds sites;
    picking leaves the model as it was."""
    protein, _, data, scaler = stripped
    n = protein.n_atoms
    default = protein.pick_waters(data, scaler=scaler)
    strict = protein.pick_waters(
        data, rules=WaterPickingRules(cutoff=4.0), scaler=scaler
    )
    assert len(strict.xyz) < len(default.xyz)
    counts = list(strict.counts.values())
    assert counts == sorted(counts, reverse=True)
    assert (strict.height >= 4.0).all()
    assert protein.n_atoms == n


@pytest.mark.integration
def test_the_free_reflections_do_not_reach_the_picks(stripped, sample_structure_pair):
    """With the scaler and the model-error estimate held fixed, changing the free
    amplitudes changes no pick: the maps the waters are picked from are computed
    from the work reflections only, so R_free stays a test of the picked waters."""
    from torchref.refinement.targets.xray import create_xray_target

    protein, _, data, scaler = stripped
    target = create_xray_target(data=data, model=protein, scaler=scaler, mode="ml")
    with torch.no_grad():
        estimate = target.sigma_a_estimate()
    picks = protein.pick_waters(data, scaler=scaler, sigma_a=estimate)

    altered = ReflectionData().load_mtz(str(sample_structure_pair["reflections"]))
    with torch.no_grad():
        altered.F[altered.free.mask] *= 1.5
    again = protein.pick_waters(altered, scaler=scaler, sigma_a=estimate)
    assert len(picks.xyz) > 50
    # On MPS, float32 splat summation order is not fixed, which can shift a
    # sub-voxel quadratic peak by ~1e-5 A between two fresh F_calc evaluations.
    torch.testing.assert_close(again.xyz, picks.xyz, atol=1e-4, rtol=1e-4)


@pytest.mark.integration
def test_a_refinement_continues_on_the_solvated_model(sample_structure_pair):
    """Removing and picking waters on a refinement's model in place leaves the
    refinement usable with no reset by the caller: it steps over the new atom set --
    targets that were built for the old one included -- on the same loss state, whose
    parameter leaves are the new atoms', and the picked waters lower R_free."""
    from torchref import LBFGSRefinement

    refinement = LBFGSRefinement(
        data_file=str(sample_structure_pair["reflections"]),
        pdb=str(sample_structure_pair["model"]),
    )
    model, data = refinement.model, refinement.reflection_data
    model.remove_atoms("resname HOH")
    refinement.refine(macro_cycles=1)
    _, r_free_dry = refinement.get_rfactor()
    n, state = model.n_atoms, refinement.loss_state

    model.solvate(data, scaler=refinement.scaler)
    assert refinement.model is model and model.n_atoms > n
    assert refinement.loss_state is state
    live = {id(p) for p in model.parameters()}
    assert any(id(leaf) in live for leaf in state.active_parameters())
    refinement.refine_scaler()
    _, r_free_wet = refinement.get_rfactor()
    assert r_free_wet < r_free_dry
    refinement.refine(macro_cycles=1)
    assert torch.isfinite(model.xyz()).all()
    assert refinement.get_rfactor()[1] < r_free_dry
