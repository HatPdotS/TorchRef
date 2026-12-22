"""Collection twinning through ``CollectionTwinScaler`` on a real dark/light pair (1DAW).

Pinned: at ``a = 0`` the twinned scaler reproduces ``difference_i`` and the absolute
``ml`` channel (``ml_twin`` against ``ml``), loss and gradient; at ``a > 0`` the loss
changes and the gradient still reaches the light model; every dataset's scaled amplitude
is the root of its twin-mixed intensity; ``ml_twin`` matches the domains at the model
error alone and adds the measurement variance to the mixture; it refuses an untwinned
scaler and the two-moment path refuses a twin; difference-refine's scaler setup masks
unmeasured mates
and closes every dataset's free set; the pooled fraction estimate stays small on
untwinned data and is applied to the scaler, unless it is flagged as the law's other
setting; and the weight calibration's log line names the calibrated row.

The law ``h,k,-l`` is not a lattice symmetry of 1DAW's monoclinic cell -- it only has to
be an involution for these checks, and it leaves some mates unmeasured, which is what
the masking check needs.
"""

import pytest
import torch

from torchref.base.targets.xray_likelihoods import rice_per_refl
from torchref.base.targets.xray_ml_intensity import twin_moment_match
from torchref.refinement.targets.collection import (
    CollectionDifferenceIntensityTarget,
    CollectionDifferenceTarget,
    CollectionMLTarget,
    CollectionMLTwinTarget,
)
from torchref.scaling import CollectionScaler, CollectionTwinScaler

pytestmark = pytest.mark.integration

LAW = "h,k,-l"


@pytest.fixture
def pair(loaded_reflection_data, sample_structure_pair):
    from torchref.cli._common import load_model
    from torchref.io import DatasetCollection
    from torchref.model import ModelCollection

    data = loaded_reflection_data
    assert data.I is not None
    models = [
        load_model(
            str(sample_structure_pair["model"]), max_res=2.05, device=data.device
        )
        for _ in range(2)
    ]
    with torch.no_grad():
        models[1].xyz.refinable_params += 0.2
    dc = DatasetCollection(device=data.device)
    dc.add_dataset("dark", data, set_as_reference=True).add_dataset("light", data)
    mc = ModelCollection(models, dark_key="dark")
    mc.add_dark().add_timepoint("light", [0.8, 0.2])
    return dc, mc


def _scaler(dc, mc, fraction=None):
    if fraction is None:
        return CollectionScaler(dc, mc).initialize()
    return CollectionTwinScaler(
        dc, mc, twin_law=LAW, twin_fraction=fraction
    ).initialize()


def _loss_and_grad(target, model):
    model.xyz.refinable_params.grad = None
    loss = target()
    loss.backward()
    return float(loss.detach()), model.xyz.refinable_params.grad.clone()


@pytest.mark.parametrize(
    "plain_cls, twin_cls",
    [
        (CollectionDifferenceIntensityTarget, CollectionDifferenceIntensityTarget),
        (CollectionMLTarget, CollectionMLTwinTarget),
    ],
)
def test_zero_fraction_reproduces_the_untwinned_rows(pair, plain_cls, twin_cls):
    dc, mc = pair
    untwinned = _scaler(dc, mc)
    light = mc.base_models[1]
    l0, g0 = _loss_and_grad(plain_cls(dc, mc, scaler=untwinned), light)
    # One fitted state for both: two scale fits agree only to a few 1e-6, which the
    # gradients amplify beyond the tolerance below.
    scaler = _scaler(dc, mc, 0.0)
    scaler.load_state_dict(untwinned.state_dict())
    twin = twin_cls(dc, mc, scaler=scaler)
    l1, g1 = _loss_and_grad(twin, light)
    # On MPS the untwinned row differs from its own repeat by about 1e-5 of the loss and
    # up to 1e-3 of the largest gradient, so only the CPU can hold the two rows to
    # round-off.
    on_cpu = g0.device.type == "cpu"
    assert l1 == pytest.approx(l0, rel=1e-5 if on_cpu else 1e-4)
    tol = 1e-5 if on_cpu else 3e-3
    assert float((g1 - g0).abs().max()) <= tol * float(g0.abs().max())

    scaler.twin_fraction = 0.3
    twin.maintenance()
    l2, g2 = _loss_and_grad(twin, light)
    assert l2 != l0
    assert torch.isfinite(g2).all() and g2.abs().sum() > 0


def test_scaled_amplitude_is_twinned(pair):
    dc, mc = pair
    scaler = _scaler(dc, mc, 0.25)
    idx = scaler.twin_index
    target = CollectionDifferenceIntensityTarget(dc, mc, scaler=scaler)
    with torch.no_grad():
        amp = target._scaled_amp_full(dc["light"], mc["light"])
        fcalc = dc["light"].structure_factors(mc["light"], recalc=True)
        amp0 = scaler.untwinned_mixed(fcalc, mc["light"].fractions).abs()
    expected = torch.sqrt(0.75 * amp0**2 + 0.25 * amp0[idx] ** 2)
    # atol for the two model evaluations, which an accelerator does not repeat bit for bit.
    atol = 1e-5 * float(amp0.mean())
    torch.testing.assert_close(amp, expected, rtol=1e-5, atol=atol)


def test_measurement_variance_is_not_averaged_over_the_domains(pair):
    dc, mc = pair
    scaler = _scaler(dc, mc, 0.4)
    index = scaler.twin_index
    target = CollectionMLTwinTarget(dc, mc, scaler=scaler)
    with torch.no_grad():
        ctx = target._loss_inputs()
        got = target._per_refl(ctx)
        own = index == torch.arange(len(index), device=index.device)
        A, eps, c = ctx.twin.F_own, ctx.epsilon, ctx.centric
        S = (eps * ctx.beta_model).expand_as(A)
        c2 = c.expand_as(A)
        A_t, S_t = twin_moment_match(
            A, A[:, index], S, S[:, index], c2, c2[:, index], 0.4, own
        )
        noise = eps * (ctx.beta - ctx.beta_model)
        expected = rice_per_refl(ctx.obs, A_t, S_t + noise, c)
    assert bool((noise > 0).all())
    ok = torch.isfinite(expected) & ctx.mask
    assert int(ok.sum()) > 1000
    torch.testing.assert_close(got[ok], expected[ok], rtol=1e-3, atol=1e-3)


def test_refusals(pair):
    dc, mc = pair
    scaler = _scaler(dc, mc)
    with pytest.raises(TypeError, match="CollectionTwinScaler"):
        CollectionMLTwinTarget(dc, mc, scaler=scaler)()
    with pytest.raises(NotImplementedError, match="two-moment"):
        _scaler(dc, mc, 0.1).forward_batched(None, None)


def test_calibration_log_names_the_row(pair, caplog):
    dc, mc = pair
    scaler = _scaler(dc, mc)
    row = CollectionDifferenceIntensityTarget(dc, mc, scaler=scaler)
    reference = CollectionDifferenceTarget(dc, mc, scaler=scaler)
    with caplog.at_level("INFO", logger="torchref"):
        row.calibrate_base_weight(reference, mc.base_models[1].parameters())
    lines = [r.getMessage() for r in caplog.records if "calibration" in r.getMessage()]
    assert len(lines) == 1
    assert f"{row.name} weight calibration against {reference.name}" in lines[0]


def test_misindexed_data_keep_the_fraction(pair, monkeypatch):
    from torchref.cli.collection_difference_refine import setup_scaler
    from torchref.refinement.model_error_estimation import twin_fraction

    dc, mc = pair
    scaler = setup_scaler(dc, mc, dc["dark"].device, twin_law=LAW, twin_fraction=0.2)
    flagged = twin_fraction.TwinFractionEstimate(0.5, float("nan"), 1, True)
    monkeypatch.setattr(twin_fraction, "estimate_twin_fraction", lambda *a, **k: flagged)
    assert scaler.refine_twin_fraction().alternative_setting
    assert scaler.twin_fraction == 0.2


def test_difference_refine_setup_masks_closes_and_estimates(pair):
    from torchref.cli.collection_difference_refine import setup_scaler

    dc, mc = pair
    free_before = {k: dc[k].rfree_flags == 0 for k in dc.keys()}
    scaler = setup_scaler(dc, mc, dc["dark"].device, twin_law=LAW, twin_fraction=0.4)
    idx, found = scaler.twin_index, scaler.twin_found
    assert not bool(found.all())
    for key in dc.keys():
        data = dc[key]
        assert torch.equal(data.masks["twin_mate"], found)
        free = data.rfree_flags == 0
        assert bool(free[free_before[key]].all())
        assert torch.equal(free[found], free[idx][found])
    est = scaler.refine_twin_fraction()
    assert 0.0 <= est.twin_fraction < 0.1
    assert scaler.twin_fraction == est.twin_fraction
