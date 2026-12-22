"""``Refinement``'s twin switch on 1DAW: refusal, restore and mis-indexed data.

Pinned: a refused ``set_twin`` changes neither the refinement nor its data, whatever the
reason; ``save_state``/``load_state`` bring back the twin fraction and with it the
R-factors, and refuse a checkpoint of another twin law; ``set_twin`` installs a new
scaler and leaves the old one untwinned; the refinement reports the scaler's own
fraction, also after ``setup_scaler``; a scaler class without a twinned form is refused; and rigid-body
refinement keeps the twin.

The law ``h,k,-l`` is not a lattice symmetry of 1DAW's cell; these checks only need a law
that relates reflections, some of them unmeasured.
"""

import pytest
import torch

from torchref.scaling import Scaler, TwinScaler

pytestmark = pytest.mark.integration

LAW = "h,k,-l"


def _refinement(sample_structure_pair, **kwargs):
    from torchref import LBFGSRefinement

    return LBFGSRefinement(
        data_file=str(sample_structure_pair["reflections"]),
        pdb=str(sample_structure_pair["model"]),
        **kwargs,
    )


def _assert_refused_unchanged(r, law, fraction, match):
    flags, masks = r.data.rfree_flags.clone(), set(r.data.masks.keys())
    target, loss_state = r.xray_target_work, r.loss_state
    with pytest.raises(ValueError, match=match):
        r.set_twin(law, fraction)
    assert r.twin_fraction is None
    assert type(r.scaler) is Scaler
    assert set(r.data.masks.keys()) == masks
    assert torch.equal(r.data.rfree_flags, flags)
    assert r.xray_target_work is target and r.loss_state is loss_state


def test_refused_twin_changes_nothing(sample_structure_pair):
    r = _refinement(sample_structure_pair, target_mode="ml")
    _assert_refused_unchanged(r, LAW, 0.1, "cannot be twinned")
    r.set_xray_target_mode("nll")
    _assert_refused_unchanged(r, "h,k,l", 0.1, "not a twin law")
    _assert_refused_unchanged(r, "-h,k,-l", 0.1, "not a twin law")
    _assert_refused_unchanged(r, "h,k", 0.1, "three")
    _assert_refused_unchanged(r, LAW, 0.7, r"\[0, 0.5\]")
    r.set_twin(LAW, 0.1)
    assert r.twin_fraction == 0.1 and "twin_mate" in r.data.masks


def test_constructor_refuses_before_fitting(sample_structure_pair):
    with pytest.raises(ValueError, match="cannot be twinned"):
        _refinement(sample_structure_pair, target_mode="ml", twin_law=LAW)


def test_state_restores_the_fraction(sample_structure_pair, tmp_path):
    kwargs = dict(target_mode="nll", twin_law=LAW)
    saved = _refinement(sample_structure_pair, twin_fraction=0.3, **kwargs)
    path = str(tmp_path / "state.pt")
    saved.save_state(path)

    fresh = _refinement(sample_structure_pair, twin_fraction=0.1, **kwargs)
    fresh.load_state(path)
    assert fresh.twin_fraction == fresh.scaler.twin_fraction == 0.3
    assert fresh.get_rfactor() == pytest.approx(saved.get_rfactor(), abs=1e-5)

    untwinned = _refinement(sample_structure_pair, target_mode="nll")
    before = untwinned.model.xyz().detach().clone()
    with pytest.raises(RuntimeError, match="twin law"):
        untwinned.load_state(path)
    assert torch.equal(untwinned.model.xyz().detach(), before)


def test_set_twin_installs_a_new_scaler(sample_structure_pair):
    r = _refinement(sample_structure_pair, target_mode="nll")
    old, before = r.scaler, r.get_rfactor()
    r.set_twin(LAW, 0.4)
    assert r.scaler is not old
    assert type(old) is Scaler and type(r.scaler) is TwinScaler
    assert r.xray_target_work._scaler is r.scaler
    assert r.get_rfactor() != before


def test_scaler_is_the_only_holder_of_the_fraction(sample_structure_pair):
    r = _refinement(
        sample_structure_pair, target_mode="nll", twin_law=LAW, twin_fraction=0.2
    )
    r.scaler.twin_fraction = 0.35
    assert r.twin_fraction == 0.35
    old = r.scaler
    r.setup_scaler()
    assert r.scaler is not old
    assert (r.twin_law, r.twin_fraction) == (LAW, 0.35)


def test_scaler_class_without_a_twinned_form_is_refused(sample_structure_pair):
    class OtherScaler(Scaler):
        pass

    r = _refinement(sample_structure_pair, target_mode="nll")
    r._scaler_class = OtherScaler
    _assert_refused_unchanged(r, LAW, 0.1, "OtherScaler has no twinned form")


def test_rigid_body_keeps_the_twin(sample_structure_pair, monkeypatch):
    """Every cutoff, above and below the 6 A target switch, scales with the twin."""
    from torchref.refinement.rigid_body_refinement import RigidBodyRefinementStep

    r = _refinement(
        sample_structure_pair, target_mode="nll", twin_law=LAW, twin_fraction=0.2
    )
    seen = []
    run = RigidBodyRefinementStep._run_one_cutoff

    def spy(self, d_min):
        ref = self.refinement
        seen.append((ref.xray_mode, ref.twin_law, ref.twin_fraction))
        return run(self, d_min)

    monkeypatch.setattr(RigidBodyRefinementStep, "_run_one_cutoff", spy)
    scaler = r.scaler
    r.refine_rigid_body(cutoffs=[8.0, 5.0], iterations_per_step=2)
    assert seen == [("ls_wunit_k1", LAW, 0.2), ("nll", LAW, 0.2)]
    assert r.scaler is scaler and r.xray_mode == "nll"
