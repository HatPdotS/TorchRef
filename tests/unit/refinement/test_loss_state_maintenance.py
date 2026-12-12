"""Unit tests for LossState.maintenance() and shared-restraints deduplication."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from torchref.model import Model
from torchref.refinement.loss_state import LossState
from torchref.refinement.targets.geometry import NonBondedTarget

_FILES = Path(__file__).resolve().parents[2] / "files"


class _DummyTarget:
    """Minimal callable target tracking maintenance invocations."""

    def __init__(self, restraints=None):
        self.restraints = restraints
        self.calls = 0

    def __call__(self):
        return torch.tensor(0.0)

    def maintenance(self):
        self.calls += 1


@pytest.mark.unit
def test_loss_state_maintenance_runs_and_filters_by_prefix():
    """LossState.maintenance() invokes target hooks and honours prefix filtering."""
    state = LossState(device=torch.device("cpu"))
    t_xray = _DummyTarget()
    t_geo = _DummyTarget()
    state.register_target("xray", t_xray, probe=False)
    state.register_target("geometry/nonbonded", t_geo, probe=False)

    state.maintenance(prefix="geometry/")
    assert t_geo.calls == 1
    assert t_xray.calls == 0

    state.maintenance()
    assert t_geo.calls == 2
    assert t_xray.calls == 1


@pytest.mark.unit
def test_loss_state_maintenance_deduplicates_shared_restraints_no_thrashing():
    """Targets sharing one Restraints object refresh once per pass and never thrash."""
    device = torch.device("cpu")
    m0 = Model(device=device).load_pdb(str(_FILES / "pdb" / "1DAW.pdb"))
    # Trigger lazy restraint build at the starting coordinates
    _ = m0.restraints
    # Build a second model sharing m0's ModelContext (and therefore its Restraints)
    m1 = Model(device=device)
    m1.ctx = m0.ctx
    m1._install_parameters(m0._current_values())

    # Move m0 by 2.0 A (triggers rebuild once) and m1 by 5.0 A (differs from m0 by 3.0 A)
    with torch.no_grad():
        m0.xyz.refinable_params.add_(2.0)
        m1.xyz.refinable_params.add_(5.0)

    state = LossState(device=device)
    state.register_target("geometry/model_0/nonbonded", NonBondedTarget(m0), probe=False)
    state.register_target("geometry/model_1/nonbonded", NonBondedTarget(m1), probe=False)

    with patch.object(
        m0.restraints,
        "rebuild_vdw_restraints",
        wraps=m0.restraints.rebuild_vdw_restraints,
    ) as spy:
        state.maintenance()
        assert spy.call_count == 1
        # Second pass at the same coordinates must not thrash against m1
        state.maintenance()
        assert spy.call_count == 1


@pytest.mark.unit
def test_loss_state_maintenance_refreshes_independent_restraints_separately():
    """Two models with separate Restraints objects both rebuild when both drift."""
    device = torch.device("cpu")
    m0 = Model(device=device).load_pdb(str(_FILES / "pdb" / "1DAW.pdb"))
    m1 = m0.copy()
    assert m0.restraints is not m1.restraints

    with torch.no_grad():
        m0.xyz.refinable_params.add_(2.5)
        m1.xyz.refinable_params.add_(2.5)

    state = LossState(device=device)
    state.register_target("geometry/model_0/nonbonded", NonBondedTarget(m0), probe=False)
    state.register_target("geometry/model_1/nonbonded", NonBondedTarget(m1), probe=False)

    with (
        patch.object(
            m0.restraints,
            "rebuild_vdw_restraints",
            wraps=m0.restraints.rebuild_vdw_restraints,
        ) as spy0,
        patch.object(
            m1.restraints,
            "rebuild_vdw_restraints",
            wraps=m1.restraints.rebuild_vdw_restraints,
        ) as spy1,
    ):
        state.maintenance()
        assert spy0.call_count == 1
        assert spy1.call_count == 1
