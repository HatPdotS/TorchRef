"""``LossState.maintenance()`` runs the hook of every target, whatever they share."""

import pytest
import torch

from torchref.model import Model
from torchref.refinement.loss_state import LossState
from torchref.refinement.targets.adp import ADPLocalityTarget
from torchref.refinement.targets.geometry import NonBondedTarget


class _CountingTarget:
    """Callable target that counts its maintenance calls."""

    def __init__(self, parameter, restraints=None):
        self.parameter = parameter
        self.restraints = restraints
        self.calls = 0

    def __call__(self):
        return (self.parameter**2).sum()

    def maintenance(self):
        self.calls += 1


def _models_on_one_context(pdb_dir):
    """Two 1DAW models on one ``ModelContext``, and so on one ``Restraints``."""
    first = Model(device=torch.device("cpu")).load_pdb(str(pdb_dir / "1DAW.pdb"))
    first.restraints
    second = Model(device=torch.device("cpu"))
    second.ctx = first.ctx
    second._install_parameters(first._current_values())
    assert second.restraints is first.restraints
    return first, second


def _move(model, distance):
    """Move every atom by ``distance`` Å in its own random direction."""
    params = model.xyz.refinable_params
    generator = torch.Generator().manual_seed(0)
    step = torch.randn(params.shape, generator=generator, dtype=params.dtype)
    with torch.no_grad():
        params.add_(distance * step / step.norm(dim=-1, keepdim=True))


def _pairs(restraints):
    """The VDW pair list as a set of (atom, atom, operation, cell offset) rows."""
    vdw = restraints.restraints["vdw"]
    rows = torch.cat(
        [vdw["indices"], vdw["symop_indices"][:, None], vdw["cell_offsets"]], dim=1
    )
    return set(map(tuple, rows.tolist()))


@pytest.mark.unit
def test_prefix_selects_the_targets_by_key():
    parameter = torch.nn.Parameter(torch.ones(1))
    xray, geometry = _CountingTarget(parameter), _CountingTarget(parameter)
    state = LossState(device=torch.device("cpu"))
    state.register_target("xray", xray, probe=False)
    state.register_target("geometry/nonbonded", geometry, probe=False)

    state.maintenance(prefix="geometry/")
    assert (xray.calls, geometry.calls) == (0, 1)

    state.maintenance()
    assert (xray.calls, geometry.calls) == (1, 2)


@pytest.mark.unit
def test_run_maintains_every_target_on_shared_restraints():
    parameter = torch.nn.Parameter(torch.ones(1))
    shared = object()
    targets = [_CountingTarget(parameter, shared) for _ in range(2)]
    state = LossState(device=torch.device("cpu"))
    for i, target in enumerate(targets):
        state.register_target(f"geometry/{i}", target, probe=False)

    state.run(torch.optim.SGD([parameter], lr=0.1), nsteps=1, log=False)

    assert [target.calls for target in targets] == [1, 1]


@pytest.mark.unit
def test_target_owned_cache_is_refreshed_on_shared_restraints(pdb_dir):
    """The k-NN list belongs to each ADP locality target, not to the restraints."""
    models = _models_on_one_context(pdb_dir)
    targets = [ADPLocalityTarget(model) for model in models]
    state = LossState(device=torch.device("cpu"))
    for i, target in enumerate(targets):
        target()
        state.register_target(f"adp/{i}/locality", target, probe=False)

    _move(models[1], 3.0)
    state.maintenance()

    for model, target in zip(models, targets):
        fresh = ADPLocalityTarget(model)
        fresh()
        assert torch.equal(target._neighbor_indices, fresh._neighbor_indices)
        assert torch.equal(target._neighbor_distances, fresh._neighbor_distances)


@pytest.mark.unit
def test_shared_pair_list_follows_whichever_model_moved(pdb_dir):
    """Drift of a model registered after the first one still rebuilds the list."""
    models = _models_on_one_context(pdb_dir)
    state = LossState(device=torch.device("cpu"))
    for i, model in enumerate(models):
        state.register_target(f"geometry/{i}/vdw", NonBondedTarget(model), probe=False)

    _move(models[1], 3.0)
    xyz = models[1].xyz().detach()
    expected = models[1].restraints.copy()
    before = _pairs(expected)
    expected.rebuild_vdw_restraints(xyz)
    assert _pairs(expected) - before, "the move must create contacts"

    state.maintenance()

    assert _pairs(models[1].restraints) == _pairs(expected)


@pytest.mark.unit
def test_separate_restraints_are_each_rebuilt(pdb_dir):
    first = Model(device=torch.device("cpu")).load_pdb(str(pdb_dir / "1DAW.pdb"))
    models = (first, first.copy())
    assert models[0].restraints is not models[1].restraints
    state = LossState(device=torch.device("cpu"))
    for i, (model, distance) in enumerate(zip(models, (2.0, 3.0))):
        state.register_target(f"geometry/{i}/vdw", NonBondedTarget(model), probe=False)
        _move(model, distance)

    state.maintenance()

    for model in models:
        assert torch.equal(model.restraints._last_vdw_build_xyz, model.xyz().detach())
