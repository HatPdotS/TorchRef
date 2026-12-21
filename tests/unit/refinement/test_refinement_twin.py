"""``Refinement``'s twin switch on 1DAW: refusal, restore and mis-indexed data.

Pinned: a refused ``set_twin`` changes neither the refinement nor its data, whatever the
reason; ``save_state``/``load_state`` bring back the twin fraction and with it the
R-factors, and refuse a checkpoint of another twin law; a fraction estimate flagged as the
law's other setting is not applied.

The law ``h,k,-l`` is not a lattice symmetry of 1DAW's cell; these checks only need a law
that relates reflections, some of them unmeasured.
"""

import pytest
import torch

from torchref.scaling.scaler import Scaler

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


def test_misindexed_data_keep_the_fraction(sample_structure_pair, monkeypatch):
    from torchref.refinement.model_error_estimation import twin_fraction

    r = _refinement(
        sample_structure_pair, target_mode="nll", twin_law=LAW, twin_fraction=0.2
    )
    flagged = twin_fraction.TwinFractionEstimate(0.5, float("nan"), 1, True)
    monkeypatch.setattr(twin_fraction, "estimate_twin_fraction", lambda *a, **k: flagged)
    assert r.refine_twin_fraction() is flagged
    assert r.twin_fraction == r.scaler.twin_fraction == 0.2
