"""Twin-fraction estimation and the twinned X-ray targets.

Pinned:

* ``estimate_twin_fraction`` recovers the fraction exactly from a perfect model, and
  without bias from a model with sigma_A-type error (Wilson statistics, independent twin
  mates), where a direct fit of the twin mixture is biased toward 0.5.
* With ``1/sigma**2`` weights the estimate is biased high under model error -- the
  reason the default weights are uniform within a shell.
* A calculation error that is the same for ``h`` and ``T h`` and concentrated at low
  resolution (solvent, scale) does not pull the estimate below the truth: every shell
  carries its own residual variance.
* Data indexed in the other setting of the twin law (``a`` near 1) are flagged rather
  than reported as a fraction of 0.5.
* Through a ``TwinScaler`` the ``nll_i`` row equals the untwinned one at ``a = 0`` and
  fits twinned data better at the true ``a``, R-factors included; ``ml_i_twin`` equals
  ``ml_i`` at ``a = 0``, prefers the true ``a``, and refuses an untwinned scaler.
* On 6JZA (P6_2, law k,h,-l) with intensities twinned at a known fraction, the estimate
  from the model's own intensities recovers it.
"""

import pytest
import torch

from torchref.base.reciprocal.twinning import build_twin_index, parse_twin_law, twin_mix
from torchref.refinement.model_error_estimation.twin_fraction import (
    estimate_twin_fraction,
)

N = 40000


def _wilson_case(seed, D, a0, sigma_frac=0.05):
    """Twin pairs (i, i + N/2), acentric Wilson truth, model correlated D with it."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.cat([torch.arange(N // 2, N), torch.arange(0, N // 2)])
    dss_half = torch.rand(N // 2, generator=g) * 0.25
    dss = torch.cat([dss_half, dss_half])
    Sig = torch.exp(-10 * dss)

    def cgauss():
        return torch.complex(torch.randn(N, generator=g), torch.randn(N, generator=g))

    F_true = cgauss() * Sig.sqrt()
    F_calc = D * F_true + (1 - D**2) ** 0.5 * cgauss() * Sig.sqrt()
    I_tw = twin_mix(F_true.abs() ** 2, idx, a0)
    sigma = sigma_frac * I_tw + 0.01 * I_tw.mean()
    I_obs = I_tw + sigma * torch.randn(N, generator=g)
    return I_obs, sigma, F_calc.abs() ** 2, idx, dss


@pytest.mark.unit
@pytest.mark.parametrize("a0", [0.0, 0.2, 0.35, 0.5])
def test_perfect_model_recovers_exactly(a0):
    I_obs, _, I_true, idx, dss = _wilson_case(0, 1.0, a0, sigma_frac=0.0)
    mask = torch.ones(N, dtype=torch.bool)
    est = estimate_twin_fraction(I_obs, I_true, idx, mask, dss)
    assert est.twin_fraction == pytest.approx(a0, abs=2e-3)
    assert est.profile.shape == est.grid.shape


@pytest.mark.unit
@pytest.mark.parametrize("D", [0.9, 0.7])
@pytest.mark.parametrize("a0", [0.1, 0.35])
def test_unbiased_under_model_error(D, a0):
    mask = torch.ones(N, dtype=torch.bool)
    estimates, direct = [], []
    for seed in range(4):
        I_obs, _, I_calc, idx, dss = _wilson_case(seed, D, a0)
        estimates.append(
            estimate_twin_fraction(I_obs, I_calc, idx, mask, dss).twin_fraction
        )
        # The direct fit: one overall scale, the twin mixture fixed in shape.
        grid = torch.linspace(0, 0.5, 501)
        ss = []
        for a in grid:
            p = twin_mix(I_calc, idx, float(a))
            k = (I_obs * p).sum() / (p * p).sum()
            ss.append(((I_obs - k * p) ** 2).sum())
        direct.append(float(grid[torch.stack(ss).argmin()]))
    mean = sum(estimates) / len(estimates)
    assert mean == pytest.approx(a0, abs=0.01)
    assert sum(direct) / len(direct) > a0 + 0.02


@pytest.mark.unit
def test_sigma_weights_are_biased_under_model_error():
    I_obs, sigma, I_calc, idx, dss = _wilson_case(0, 0.9, 0.2)
    mask = torch.ones(N, dtype=torch.bool)
    weighted = estimate_twin_fraction(I_obs, I_calc, idx, mask, dss, sigma=sigma)
    uniform = estimate_twin_fraction(I_obs, I_calc, idx, mask, dss)
    assert weighted.twin_fraction > uniform.twin_fraction + 0.03
    assert uniform.twin_fraction == pytest.approx(0.2, abs=0.015)


@pytest.mark.unit
@pytest.mark.parametrize("a0", [0.0, 0.2])
def test_low_resolution_error_common_to_twin_mates(a0):
    # The shared factor is exp(N(0, 1)) at d* = 0 and fades by d* ~ 0.1 / Å; the
    # strongest reflections carry it. A single residual variance over all shells gives
    # about -0.06 and 0.17 on this kind of case.
    grid = torch.linspace(-0.3, 0.5, 801)
    mask = torch.ones(N, dtype=torch.bool)
    estimates = []
    for seed in range(4):
        I_obs, _, I_calc, idx, dss = _wilson_case(seed, 0.9, a0)
        g = torch.Generator().manual_seed(100 + seed)
        half = torch.randn(N // 2, generator=g)
        common = torch.exp(torch.cat([half, half]) * torch.exp(-dss / 0.01))
        est = estimate_twin_fraction(
            I_obs, I_calc * common, idx, mask, dss, fractions=grid
        )
        estimates.append(float(est.grid[est.profile.argmin()]))
    assert sum(estimates) / len(estimates) == pytest.approx(a0, abs=0.012)


@pytest.mark.unit
def test_alternative_setting_is_flagged():
    mask = torch.ones(N, dtype=torch.bool)
    I_obs, _, I_calc, idx, dss = _wilson_case(0, 0.9, 0.9)
    flipped = estimate_twin_fraction(I_obs, I_calc, idx, mask, dss)
    assert flipped.alternative_setting
    I_obs, _, I_calc, idx, dss = _wilson_case(0, 0.9, 0.45)
    assert not estimate_twin_fraction(I_obs, I_calc, idx, mask, dss).alternative_setting


@pytest.fixture(scope="module")
def twinned_6jza():
    """6JZA intensities computed from its own model, twinned at 0.3, 3 % noise."""
    from torchref import ROOT_TORCHREF, read_pdb
    from torchref.io import ReflectionData

    src = ReflectionData()
    src.load_mtz(f"{ROOT_TORCHREF}/tests/files/mtz/6JZA.mtz")
    model = read_pdb(f"{ROOT_TORCHREF}/tests/files/pdb/6JZA_af.pdb")
    hkl = src.hkl
    with torch.no_grad():
        I = (model(hkl).abs() ** 2).to(hkl.device)
    ti = build_twin_index(hkl, parse_twin_law("k,h,-l"), src.spacegroup)
    I_tw = twin_mix(I, ti.index, 0.3)
    g = torch.Generator().manual_seed(5)
    sigI = 0.03 * I_tw + 0.01 * I_tw.mean()
    I_obs = I_tw + sigI * torch.randn(len(I), generator=g).to(I.device)
    data = ReflectionData.from_tensors(
        hkl=hkl,
        F=I_obs.clamp(min=0.0).sqrt(),
        F_sigma=sigI / (2 * I_obs.clamp(min=1e-3 * float(I_obs.mean())).sqrt()),
        I=I_obs,
        I_sigma=sigI,
        cell=src.cell,
        spacegroup=src.spacegroup,
        rfree_flags=src.rfree_flags,
        device=str(hkl.device),
    )
    return data, model, ti


@pytest.mark.integration
def test_recovers_known_fraction_on_6jza(twinned_6jza):
    from torchref.base.reciprocal import get_scattering_vectors

    data, model, ti = twinned_6jza
    with torch.no_grad():
        I_calc = model(data.hkl).abs() ** 2
    dss = torch.norm(get_scattering_vectors(data.hkl, data.cell), dim=1) ** 2
    est = estimate_twin_fraction(data.I, I_calc, ti.index, ti.found, dss)
    assert est.twin_fraction == pytest.approx(0.3, abs=0.01)


@pytest.mark.integration
def test_twin_scaler_targets(twinned_6jza):
    from torchref.refinement.targets.xray import create_xray_target
    from torchref.scaling import Scaler
    from torchref.scaling.twin import TwinScaler

    data, model, _ = twinned_6jza
    scaler = Scaler(model, data)
    scaler.initialize()
    nll_i = create_xray_target(data=data, model=model, scaler=scaler, mode="nll_i")
    ml_i = create_xray_target(data=data, model=model, scaler=scaler, mode="ml_i")
    twin_ml = create_xray_target(
        data=data, model=model, scaler=scaler, mode="ml_i_twin"
    )
    with torch.no_grad():
        plain, plain_ml = float(nll_i()), float(ml_i())
        with pytest.raises(TypeError, match="TwinScaler"):
            twin_ml()
        TwinScaler.convert(scaler).set_twin("k,h,-l", 0.0)
        assert float(nll_i()) == plain
        for t in (ml_i, twin_ml):
            t.maintenance()
        assert float(twin_ml()) == pytest.approx(plain_ml, rel=1e-5)
    # Each fraction is compared with the scale fitted to it, as refinement does: with
    # the scale left unfitted, its errors are shared by h and T h, and the moment match,
    # which takes the domains' errors as independent, is overconfident.
    fits = {}
    for a in (0.0, 0.3):
        scaler.set_twin_fraction(a)
        scaler.refine_lbfgs()
        nll_i.maintenance()
        twin_ml.maintenance()
        with torch.no_grad():
            fits[a] = float(nll_i()), float(twin_ml()), nll_i.get_rfactor()
    assert fits[0.3][0] < fits[0.0][0]
    assert fits[0.3][1] < fits[0.0][1]
    (rw0, rf0), (rw3, rf3) = fits[0.0][2], fits[0.3][2]
    assert rw3 < rw0 and rf3 < rf0
