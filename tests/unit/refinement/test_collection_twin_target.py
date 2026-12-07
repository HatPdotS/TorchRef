"""The ``difference_twin_i`` collection row on a real dark/light pair (1DAW).

Pinned: at ``a = 0`` the row reproduces ``difference_i``, loss and gradient, to float32
reduction noise;
at ``a > 0`` the loss changes and the gradient still reaches the light model;
reflections without a measured mate are masked; the R-factor amplitude is the root of the
twinned intensity; ``estimate_twin_fraction`` returns a value in range and applies it.

The law ``h,k,-l`` is not a lattice symmetry of 1DAW's monoclinic cell -- it only has to
be an involution for these checks, and it leaves some mates unmeasured, which is what
the masking check needs.
"""

import pytest
import torch

from torchref.base.reciprocal.twinning import build_twin_index, parse_twin_law
from torchref.refinement.targets.collection import (
    CollectionDifferenceIntensityTarget,
    CollectionTwinnedDifferenceIntensityTarget,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def pair(loaded_reflection_data, sample_structure_pair):
    from torchref.cli._common import load_model
    from torchref.io import DatasetCollection
    from torchref.model import ModelCollection
    from torchref.scaling import CollectionScaler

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
    scaler = CollectionScaler(dc, mc).initialize()
    ti = build_twin_index(dc.hkl, parse_twin_law("h,k,-l"), dc.spacegroup)
    return dc, mc, scaler, ti


def _loss_and_grad(target, model):
    model.xyz.refinable_params.grad = None
    loss = target()
    loss.backward()
    return float(loss.detach()), model.xyz.refinable_params.grad.clone()


def test_zero_fraction_reproduces_the_untwinned_row(pair):
    dc, mc, scaler, ti = pair
    plain = CollectionDifferenceIntensityTarget(dc, mc, scaler=scaler)
    twin = CollectionTwinnedDifferenceIntensityTarget(
        dc, mc, scaler=scaler, twin_index=ti.index, twin_found=None, twin_fraction=0.0
    )
    light = mc.base_models[1]
    l0, g0 = _loss_and_grad(plain, light)
    l1, g1 = _loss_and_grad(twin, light)
    # Same expression. On an accelerator the density splat and the reductions are not
    # bit-reproducible; run-to-run spread on MPS reaches ~2e-5 of the largest gradient.
    assert l1 == pytest.approx(l0, rel=1e-5)
    assert float((g1 - g0).abs().max()) <= 1e-4 * float(g0.abs().max())

    twin.set_twin_fraction(0.3)
    l2, g2 = _loss_and_grad(twin, light)
    assert l2 != l0
    assert torch.isfinite(g2).all() and g2.abs().sum() > 0


def test_missing_mates_are_masked(pair):
    dc, mc, scaler, ti = pair
    assert not bool(ti.found.all())
    twin = CollectionTwinnedDifferenceIntensityTarget(
        dc,
        mc,
        scaler=scaler,
        twin_index=ti.index,
        twin_found=ti.found,
        twin_fraction=0.2,
    )
    with torch.no_grad():
        mask = twin._loss_inputs(recalc=True).mask
    assert not bool((mask & ~ti.found.unsqueeze(0)).any())


def test_rfactor_amplitude_is_twinned(pair):
    dc, mc, scaler, ti = pair
    twin = CollectionTwinnedDifferenceIntensityTarget(
        dc,
        mc,
        scaler=scaler,
        twin_index=ti.index,
        twin_found=ti.found,
        twin_fraction=0.25,
    )
    with torch.no_grad():
        amp0 = twin._scaled_amp_full(dc["dark"], mc["dark"])
        amp = twin._rfactor_amp(dc["dark"], mc["dark"])
    expected = torch.sqrt(0.75 * amp0**2 + 0.25 * amp0[ti.index.long()] ** 2)
    # atol: the root of a near-zero intensity amplifies rounding of the mixture.
    assert torch.allclose(amp, expected, rtol=1e-5, atol=1e-3)


def test_estimate_twin_fraction_applies(pair):
    dc, mc, scaler, ti = pair
    twin = CollectionTwinnedDifferenceIntensityTarget(
        dc,
        mc,
        scaler=scaler,
        twin_index=ti.index,
        twin_found=ti.found,
        twin_fraction=0.4,
    )
    est = twin.estimate_twin_fraction()
    assert 0.0 <= est.twin_fraction <= 0.5
    assert twin.twin_fraction == est.twin_fraction
    # 1DAW is not twinned by this (non-)law, so the estimate stays small.
    assert est.twin_fraction < 0.1
    with pytest.raises(ValueError):
        twin.set_twin_fraction(0.6)
