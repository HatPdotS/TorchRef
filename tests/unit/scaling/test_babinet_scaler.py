"""Unit tests for BabinetScaler."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from torchref.config import get_float_dtype
from torchref.io import ReflectionData
from torchref.model import ModelFT
from torchref.scaling import BabinetScaler, ScalerBase

_FILES = Path(__file__).resolve().parents[2] / "files"


def _devices():
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available() and get_float_dtype() != torch.float64:
        devs.append(torch.device("mps"))
    return devs


@pytest.mark.unit
def test_babinet_factor_limits_and_clamps():
    """babinet_factor -> 1 - k at s=0, -> 1 at high s, and clamps k_sol/B_sol."""
    scaler = BabinetScaler(k_babinet_init=0.4, b_babinet_init=50.0, device=torch.device("cpu"))
    assert scaler.k_babinet().detach().item() == pytest.approx(0.4, rel=1e-5)
    assert scaler.b_babinet().detach().item() == pytest.approx(50.0, rel=1e-5)

    s_half_sq = torch.tensor([0.0, 0.01, 0.25, 1.0], dtype=get_float_dtype())
    fac = scaler.babinet_factor(s_half_sq).detach()
    assert float(fac[0]) == pytest.approx(0.6, rel=1e-5)
    assert float(fac[-1]) > 0.999
    assert bool((fac[1:] > fac[:-1]).all())

    # Out-of-range raw log parameters stay clamped inside physical bounds
    with torch.no_grad():
        scaler.log_k_babinet.fill_(50.0)
        scaler.log_b_babinet.fill_(50.0)
    assert scaler.k_babinet().detach().item() == pytest.approx(1.0, rel=1e-5)
    assert scaler.b_babinet().detach().item() == pytest.approx(500.0, rel=1e-5)

    with torch.no_grad():
        scaler.log_k_babinet.fill_(-50.0)
        scaler.log_b_babinet.fill_(-50.0)
    assert scaler.k_babinet().detach().item() == pytest.approx(1e-4, rel=1e-5)
    assert scaler.b_babinet().detach().item() == pytest.approx(1.0, rel=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize("device", _devices())
def test_babinet_scaler_forward_1d_2d_and_masked(device):
    """forward scales 1D, batched 2D, and masked fcalc consistently and differentiably."""
    data = ReflectionData(device=device).load_mtz(str(_FILES / "mtz" / "1DAW.mtz"))
    model = ModelFT(max_res=data.d_min, device=device).load_pdb(str(_FILES / "pdb" / "1DAW.pdb"))
    with torch.no_grad():
        fcalc = data.structure_factors(model)

    scaler = BabinetScaler(data=data, device=device).initialize(fcalc)
    out_1d = scaler(fcalc)
    assert out_1d.shape == fcalc.shape
    assert out_1d.device.type == device.type

    # 2D batch broadcasts identically
    fcalc_batch = torch.stack([fcalc, 2.0 * fcalc], dim=0)
    out_2d = scaler(fcalc_batch)
    assert out_2d.shape == fcalc_batch.shape
    assert torch.allclose(out_2d[0], out_1d, rtol=1e-5, atol=1e-5)
    assert torch.allclose(out_2d[1], 2.0 * out_1d, rtol=1e-5, atol=1e-4)

    # Masked subset matches slicing the full scaled output
    mask = data.masks().to(torch.bool)
    if not bool(mask.all()):
        out_masked = scaler(fcalc[mask])
        assert torch.allclose(out_masked, out_1d[mask], rtol=1e-5, atol=1e-5)

    # Gradients flow to both fcalc and Babinet parameters
    fcalc_grad = fcalc.detach().clone().requires_grad_(True)
    loss = scaler(fcalc_grad).abs().pow(2).mean()
    loss.backward()
    assert fcalc_grad.grad is not None and torch.isfinite(fcalc_grad.grad).all()
    assert scaler.log_k_babinet.grad is not None and torch.isfinite(scaler.log_k_babinet.grad)
    assert scaler.log_b_babinet.grad is not None and torch.isfinite(scaler.log_b_babinet.grad)


@pytest.mark.unit
def test_babinet_scaler_refines_1daw_better_than_no_solvent():
    """BabinetScaler.refine_lbfgs lowers R_work and R_free on 1DAW relative to ScalerBase."""
    device = torch.device("cpu")
    data = ReflectionData(device=device).load_mtz(str(_FILES / "mtz" / "1DAW.mtz"))
    model = ModelFT(max_res=data.d_min, device=device).load_pdb(str(_FILES / "pdb" / "1DAW.pdb"))
    with torch.no_grad():
        fcalc = data.structure_factors(model)

    plain = ScalerBase(data=data, n_iso_coeff=1, device=device)
    plain.initialize(fcalc)
    plain_metrics = plain.refine_lbfgs(fcalc, nsteps=2, max_iter=50)

    babinet = BabinetScaler(data=data, device=device).initialize(fcalc)
    babinet_metrics = babinet.refine_lbfgs(fcalc, nsteps=2, max_iter=50)

    assert babinet_metrics["rwork"][-1] < plain_metrics["rwork"][-1]
    assert babinet_metrics["rfree"][-1] < plain_metrics["rfree"][-1]
    assert 0.0 < babinet.k_babinet().detach().item() <= 1.0
    assert 1.0 <= babinet.b_babinet().detach().item() <= 500.0


@pytest.mark.unit
def test_babinet_scaler_empty_init_set_data_and_state_dict():
    """BabinetScaler supports empty init + set_data + initialize and state_dict round-trip."""
    device = torch.device("cpu")
    data = ReflectionData(device=device).load_mtz(str(_FILES / "mtz" / "1DAW.mtz"))
    model = ModelFT(max_res=data.d_min, device=device).load_pdb(str(_FILES / "pdb" / "1DAW.pdb"))
    with torch.no_grad():
        fcalc = data.structure_factors(model)

    scaler = BabinetScaler(device=device)
    scaler.set_data(data)
    scaler.initialize(fcalc)
    scaler.refine_lbfgs(fcalc, nsteps=1, max_iter=20)
    expected = scaler(fcalc).detach()

    saved = scaler.state_dict()
    reloaded = BabinetScaler(data=data, device=device).initialize(fcalc)
    reloaded.load_state_dict(saved)
    assert torch.allclose(reloaded(fcalc), expected, rtol=1e-6, atol=1e-6)
