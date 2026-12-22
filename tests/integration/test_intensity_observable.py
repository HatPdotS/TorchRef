"""Intensity targets consume measured observations and their uncertainties."""

import pytest
import torch

pytestmark = pytest.mark.integration


@pytest.fixture
def refinement(sample_structure_pair):
    """Fit a fresh 1DAW refinement for each mutable target check."""
    from torchref import LBFGSRefinement

    ref = LBFGSRefinement(
        data_file=str(sample_structure_pair["reflections"]),
        pdb=str(sample_structure_pair["model"]),
        target_mode="ml",
    )
    ref.get_scales()
    return ref


def _t(refinement, mode, use_set="work"):
    from torchref.refinement.targets.xray.factory import create_xray_target

    return create_xray_target(
        data=refinement.reflection_data,
        model=refinement.model,
        scaler=refinement.scaler,
        mode=mode,
        use_set=use_set,
    )


INTENSITY_MODES = ["nll_i", "ml_i"]


@pytest.mark.parametrize("mode", INTENSITY_MODES)
def test_the_row_is_selectable_and_reads_intensities(refinement, mode):
    """An intensity row comes out of the factory and ``get_data`` returns the I columns."""
    t = _t(refinement, mode)
    assert t.observable == "intensity"
    obs, calc, sigma, centric, sub = t.get_data()
    data = refinement.reflection_data

    torch.testing.assert_close(obs, data.work.I)
    torch.testing.assert_close(sigma, data.work.sigI)
    # The model is the SQUARED scaled amplitude, not the amplitude.
    torch.testing.assert_close(calc, sub.select(t.get_F_calc_scaled(recalc=False) ** 2))
    assert obs.shape == calc.shape == sigma.shape == (sub.n,)
    assert centric.shape == (sub.n,)


def test_the_intensity_model_is_the_squared_scaled_amplitude(refinement):
    """``get_I_calc_scaled`` squares the SCALED amplitude, not the raw one."""
    t = _t(refinement, "nll_i")
    with torch.no_grad():
        amp = t.get_F_calc_scaled(recalc=False)
        inten = t.get_I_calc_scaled(recalc=False)
    torch.testing.assert_close(inten, amp**2, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("mode", INTENSITY_MODES)
def test_rfactors_stay_on_amplitudes(refinement, mode):
    """An intensity row reports the SAME R-factors as an amplitude row."""
    r_i = _t(refinement, mode).get_rfactor()
    r_a = _t(refinement, "nll").get_rfactor()
    assert r_i == pytest.approx(r_a, abs=1e-9)


@pytest.mark.parametrize("mode", INTENSITY_MODES)
def test_the_loss_is_finite_differentiable_and_summed(refinement, mode):
    t = _t(refinement, mode)
    loss = t.forward()
    assert torch.isfinite(loss) and loss.ndim == 0
    loss.backward()
    grads = [
        p.grad
        for p in refinement.model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert grads, "no gradient reached the model"
    assert all(torch.isfinite(g).all() for g in grads)
    refinement.model.zero_grad(set_to_none=True)


@pytest.mark.parametrize("use_set", ["work", "free"])
@pytest.mark.parametrize("mode", INTENSITY_MODES)
def test_a_reflections_residual_does_not_depend_on_the_arrays_length(
    refinement, use_set, mode
):
    """``residuals()`` restricted to a subset must equal ``forward()`` on that subset."""
    t = _t(refinement, mode, use_set=use_set)
    sub = t._subset()
    with torch.no_grad():
        fwd = t.forward()
        summed = t.residuals().index_select(0, sub.indices).sum()
    torch.testing.assert_close(summed, fwd, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "cls_name", ["NLLIntensityXrayTarget", "MLIntensityXrayTarget"]
)
def test_missing_intensities_raise_at_construction_not_at_forward(refinement, cls_name):
    """LossState probes ``forward()`` at registration, so a missing column has to be
    caught in ``__init__`` or it surfaces from deep inside setup with no mention of why.
    """
    import copy

    import torchref.refinement.targets.xray as xray

    data = copy.copy(refinement.reflection_data)
    data.I = None

    with pytest.raises(ValueError, match="dataset carries none"):
        getattr(xray, cls_name)(
            data=data, model=refinement.model, scaler=refinement.scaler
        )


def test_ml_i_is_ml_full_on_strong_reflections_and_keeps_the_negative_ones(refinement):
    """Where ``I >> sigma_I`` an intensity error is an amplitude error, so ``ml_i``
    and ``ml_full`` score a reflection alike up to the Jacobian ``log 2|F_obs|``.
    That holds only if the corrected intensities, their sigmas, ``alpha * |F_calc|``
    and ``beta_model`` all reach the kernel on one scale. Negative intensities, which
    the amplitude row sees only through French-Wilson, are scored as measured.
    """
    data = refinement.reflection_data
    with torch.no_grad():
        r_i = _t(refinement, "ml_i").residuals()
        r_f = _t(refinement, "ml_full").residuals()
        F_obs, _ = data.get_corrected_data()
        I, sigI = data.all.I, data.all.sigI

    strong = I / sigI > 30
    assert int(strong.sum()) > 1000, "vacuous: 1DAW should have strong reflections"
    gap = (r_i - r_f - torch.log(2.0 * F_obs))[strong]
    # A mean, not a maximum: the agreement is first order in sigma_F / F times the
    # reflection's squared deviate, so single outliers of the model sit well above it.
    assert gap.abs().mean().item() < 0.01

    negative = I < 0
    assert int(negative.sum()) > 100, "vacuous: 1DAW should have negative intensities"
    assert torch.isfinite(r_i[negative]).all()
