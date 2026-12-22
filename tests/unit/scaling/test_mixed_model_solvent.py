"""A ``Scaler`` over a ``MixedModel`` mixes member solvents at the live fractions."""

import copy

import pytest
import torch

from tests.fixtures.precision import cpu_double_precision
from torchref.config import get_float_dtype
from torchref.io import ReflectionData
from torchref.io.datasets.collection import DatasetCollection
from torchref.model import MixedModel, ModelCollection, ModelFT
from torchref.scaling import Scaler, SolventModel
from torchref.scaling.collection_scaler import CollectionScaler

pytestmark = pytest.mark.integration

CPU = torch.device("cpu")


def _displaced(model, sigma=0.8):
    """A copy of ``model`` with every refinable coordinate moved by ``sigma`` Å rms."""
    moved = model.copy()
    gen = torch.Generator().manual_seed(123)
    with torch.no_grad():
        params = moved.xyz.refinable_params
        shift = torch.randn(params.shape, generator=gen, dtype=params.dtype) * sigma
        params.add_(shift.to(params.device))
    return moved


@pytest.fixture(scope="module")
def structure(mtz_dir, pdb_dir):
    """1DAW's data, its model and a displaced second state, on the CPU."""
    data = ReflectionData(device=CPU).load_mtz(str(mtz_dir / "1DAW.mtz"))
    first = ModelFT(max_res=data.d_min, device=CPU).load_pdb(str(pdb_dir / "1DAW.pdb"))
    return data, first, _displaced(first)


def _mixed_scaler(data, members, fractions, **kwargs):
    mixed = MixedModel(list(members), initial_fractions=fractions, **kwargs)
    return mixed, Scaler(mixed, data).initialize()


def _set_fractions(mixed, fractions):
    with torch.no_grad():
        mixed.fraction_params.copy_(
            torch.log(torch.as_tensor(fractions, dtype=mixed.fraction_params.dtype))
        )


def _member_solvents(data, members):
    """Each member's raw F_sol from its own standalone ``SolventModel``."""
    solvents = []
    for member in members:
        solvent = SolventModel(member, radius=1.1)
        solvent.update_solvent()
        solvents.append(solvent.get_rec_solvent(data.hkl))
    return solvents


def _assert_close(actual, expected, rel=1e-5):
    assert (actual - expected).abs().max() <= rel * expected.abs().max()


def test_the_solvent_follows_the_fractions_without_an_update(structure):
    """After a fraction change the scaled mixture is the one a fresh evaluation at
    those fractions gives, with no ``update_solvent()`` in between."""
    data, first, second = structure
    mixed, scaler = _mixed_scaler(data, [first, second], [0.7, 0.3])
    f_sol = _member_solvents(data, [first, second])
    with torch.no_grad():
        fcalc = mixed(data.hkl)
        before = scaler(fcalc)
        _set_fractions(mixed, [0.2, 0.8])
        after = scaler(fcalc)
        expected = scaler(fcalc, f_sol_override=0.2 * f_sol[0] + 0.8 * f_sol[1])
    _assert_close(after, expected)
    assert (after - before).abs().max() > 1e-2 * before.abs().max()


def test_repeated_backward_passes_do_not_share_a_graph(structure):
    """No autograd graph is kept between evaluations, in the scaler or its caches."""
    data, first, second = structure
    mixed, scaler = _mixed_scaler(data, [first, second], [0.7, 0.3])
    fcalc = mixed(data.hkl).detach()
    grads = []
    for _ in range(2):
        (grad,) = torch.autograd.grad(scaler(fcalc).abs().sum(), mixed.fraction_params)
        grads.append(grad)
    assert torch.equal(*grads)
    assert not any(f.requires_grad for f in scaler._f_sol_raw_components.values())


def test_the_fraction_gradient_matches_a_finite_difference(mtz_dir, pdb_dir):
    """In float64, d(loss)/d(fraction parameters) agrees with a central difference for
    atoms and solvent together, and the solvent contributes a part of it."""
    with cpu_double_precision():
        data = ReflectionData(device=CPU).load_mtz(str(mtz_dir / "1DAW.mtz"))
        first = ModelFT(max_res=data.d_min, device=CPU).load_pdb(
            str(pdb_dir / "1DAW.pdb")
        )
        mixed, scaler = _mixed_scaler(data, [first, _displaced(first)], [0.7, 0.3])
        params = mixed.fraction_params
        assert params.dtype == torch.float64
        with torch.no_grad():
            members = torch.stack([m(data.hkl) for m in mixed.models])
        f_obs = data.get_corrected_data()[0]

        def loss(solvent_fractions=None):
            override = None
            if solvent_fractions is not None:
                override = scaler.get_mixed_solvent_raw(solvent_fractions)
            fractions = mixed.fractions
            fcalc = fractions[0] * members[0] + fractions[1] * members[1]
            scaled = scaler(fcalc, f_sol_override=override)
            return ((scaled.abs() - f_obs) ** 2).mean()

        (grad,) = torch.autograd.grad(loss(), params)
        (atoms_only,) = torch.autograd.grad(loss(mixed.fractions.detach()), params)

        step = 1e-5
        numeric = torch.zeros_like(params)
        with torch.no_grad():
            for i in range(len(params)):
                values = []
                for sign in (1.0, -1.0):
                    params[i] += sign * step
                    values.append(loss())
                    params[i] -= sign * step
                numeric[i] = (values[0] - values[1]) / (2 * step)

        torch.testing.assert_close(grad, numeric, rtol=1e-6, atol=0.0)
        assert (grad - atoms_only).abs().max() > 1e-2 * grad.abs().max()


def test_members_on_different_grids(structure, pdb_dir):
    """Each member's mask is built and transformed on that member's own grid."""
    data, first, _ = structure
    coarse = ModelFT(max_res=1.3 * data.d_min, device=CPU).load_pdb(
        str(pdb_dir / "1DAW.pdb")
    )
    assert tuple(coarse.grid_shape) != tuple(first.grid_shape)

    _, scaler = _mixed_scaler(data, [first, coarse], [0.4, 0.6])

    f_sol = _member_solvents(data, [first, coarse])
    _assert_close(scaler._get_f_sol_raw(), 0.4 * f_sol[0] + 0.6 * f_sol[1])


def test_identical_members_equal_the_single_model(structure):
    """Splitting one model into two equal members changes neither F_calc nor the fit."""
    data, first, _ = structure
    single = Scaler(first, data).initialize()
    mixed, scaler = _mixed_scaler(data, [first, first.copy()], [0.4, 0.6])
    with torch.no_grad():
        fcalc = first(data.hkl)
        expected = single(fcalc)
        # F_calc and the bulk solvent nearly cancel at low resolution, where each is about
        # 20 times their sum: float32 round-off is relative to them, not to the sum.
        protein = single(fcalc, f_sol_override=torch.zeros_like(fcalc))
        terms = protein.abs() + (expected - protein).abs()
        assert (scaler(mixed(data.hkl)) - expected).abs().max() <= 1e-5 * terms.max()

    metrics = scaler.refine_lbfgs(nsteps=1, max_iter=20)
    reference = single.refine_lbfgs(nsteps=1, max_iter=20)
    assert metrics["rwork"][-1] == pytest.approx(reference["rwork"][-1], abs=1e-3)
    assert metrics["rwork"][-1] < 0.3


def test_agrees_with_the_collection_scaler(structure):
    """The same mixture scaled by a ``CollectionScaler`` with the same scale parameters
    gives the same structure factors."""
    data, first, second = structure
    datasets = DatasetCollection(device=CPU)
    datasets.add_dataset("dark", data, set_as_reference=True)
    # The collection reindexes its members; both scalers get the reindexed data.
    data = datasets["dark"]
    mixed, scaler = _mixed_scaler(data, [first, second], [0.7, 0.3])
    models = ModelCollection([first, second], dark_key="dark")
    models.add_dark()
    joint = CollectionScaler(datasets, models, device=CPU).initialize()
    with torch.no_grad():
        joint.c_iso.copy_(scaler.c_iso)

        fcalc = mixed(data.hkl)
        _assert_close(scaler(fcalc), joint.forward_mixed(fcalc, mixed.fractions))


@pytest.mark.parametrize("frozen", [False, True])
def test_the_scale_fit_leaves_the_fractions_alone(structure, frozen):
    """``refine_lbfgs`` moves the scaler's parameters only: the fractions keep their
    values, their ``requires_grad`` and an empty gradient."""
    data, first, second = structure
    mixed, scaler = _mixed_scaler(
        data, [first, second], [0.7, 0.3], frozen_fractions=frozen
    )
    before = mixed.fraction_params.detach().clone()
    k_before = scaler.solvent.log_k_solvent.detach().clone()

    metrics = scaler.refine_lbfgs(nsteps=1, max_iter=10)

    assert metrics["rwork"][-1] < 0.5
    assert not torch.equal(scaler.solvent.log_k_solvent, k_before)
    assert torch.equal(mixed.fraction_params, before)
    assert mixed.fraction_params.requires_grad is not frozen
    assert mixed.fraction_params.grad is None


def test_an_atom_set_change_rebuilds_that_members_solvent(structure):
    """Removing atoms from one member renews its mask and leaves the other's."""
    data, first, second = structure
    edited = second.copy()
    mixed, scaler = _mixed_scaler(data, [first, edited], [0.5, 0.5])
    with torch.no_grad():
        scaler(mixed(data.hkl))
    masks = [s.solvent_mask for s in scaler._component_solvent_models]

    edited.remove_atoms("resname HOH")
    f_sol = _member_solvents(data, [first, edited])
    _assert_close(scaler._get_f_sol_raw(), 0.5 * f_sol[0] + 0.5 * f_sol[1])

    renewed = [s.solvent_mask for s in scaler._component_solvent_models]
    assert renewed[0] is masks[0]
    assert not torch.equal(renewed[1], masks[1])


def test_moved_coordinates_wait_for_update_solvent(structure):
    """Every member's mask follows its coordinates through ``update_solvent()``."""
    data, first, second = structure
    members = [first.copy(), first.copy()]
    _, scaler = _mixed_scaler(data, members, [0.5, 0.5])
    before = scaler._get_f_sol_raw()
    with torch.no_grad():
        for member in members:
            member.xyz.refinable_params.copy_(second.xyz.refinable_params)
    assert torch.equal(scaler._get_f_sol_raw(), before)

    scaler.update_solvent()
    _assert_close(scaler._get_f_sol_raw(), _member_solvents(data, [second])[0])


def test_a_checkpoint_restores_every_members_solvent(structure):
    """A state dict loaded into a scaler that already evaluated other coordinates
    reproduces the saved scaler's output."""
    data, first, second = structure
    mixed, scaler = _mixed_scaler(data, [first, second], [0.7, 0.3])
    scaler.refine_lbfgs(nsteps=1, max_iter=5)

    _, other = _mixed_scaler(data, [first, first.copy()], [0.7, 0.3])
    with torch.no_grad():
        fcalc = mixed(data.hkl)
        expected = scaler(fcalc)
        assert not torch.allclose(other(fcalc), expected)
        other.load_state_dict(copy.deepcopy(scaler.state_dict()))
        assert torch.equal(other(fcalc), expected)


@pytest.mark.gpu
def test_a_device_move_carries_every_member(mtz_dir, pdb_dir, gpu_device):
    """After ``.to()`` of the parts, the scaled mixture is the CPU's."""
    data = ReflectionData(device=CPU).load_mtz(str(mtz_dir / "1DAW.mtz"))
    first = ModelFT(max_res=data.d_min, device=CPU).load_pdb(str(pdb_dir / "1DAW.pdb"))
    mixed, scaler = _mixed_scaler(data, [first, _displaced(first)], [0.7, 0.3])
    with torch.no_grad():
        fcalc = mixed(data.hkl)
        expected = scaler(fcalc)
        for part in (data, mixed, scaler):
            part.to(gpu_device)
        moved = scaler(fcalc.to(gpu_device))
        assert moved.device.type == gpu_device.type
        _assert_close(moved.cpu(), expected)
        scaler.update_solvent()
        _assert_close(scaler(fcalc.to(gpu_device)).cpu(), expected, rel=1e-3)


def test_solvent_model_refuses_a_mixture(structure):
    """One mask cannot describe a mixture, so a bare ``SolventModel`` says so."""
    _, first, second = structure
    with pytest.raises(TypeError, match="Scaler"):
        SolventModel(MixedModel([first, second]))
