"""Unit tests for native MixedModel bulk-solvent support in SolventModel and Scaler."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from torchref.config import get_float_dtype
from torchref.io import ReflectionData
from torchref.model import MixedModel, ModelFT
from torchref.refinement.targets.xray import create_xray_target
from torchref.scaling import Scaler, SolventModel

_FILES = Path(__file__).resolve().parents[2] / "files"


def _devices():
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available() and get_float_dtype() != torch.float64:
        devs.append(torch.device("mps"))
    return devs


def _load_1daw_pair(device: torch.device, shift: float = 1.5):
    data = ReflectionData(device=device).load_mtz(str(_FILES / "mtz" / "1DAW.mtz"))
    m0 = ModelFT(max_res=data.d_min, device=device).load_pdb(str(_FILES / "pdb" / "1DAW.pdb"))
    m1 = m0.copy()
    if shift != 0.0:
        gen = torch.Generator(device="cpu").manual_seed(123)
        delta = torch.randn(m1.xyz().shape, generator=gen, dtype=m1.dtype_float) * shift
        with torch.no_grad():
            m1.xyz.refinable_params.add_(delta.to(device))
            m1.reset_cache()
    return data, m0, m1


@pytest.mark.unit
@pytest.mark.parametrize("device", _devices())
def test_mixed_model_solvent_matches_linear_combination_of_members(device):
    """MixedModel mask and F_sol equal the fraction-weighted sum of its members'."""
    data, m0, m1 = _load_1daw_pair(device, shift=1.5)
    fractions = [0.3, 0.7]
    mixed = MixedModel([m0, m1], initial_fractions=fractions, frozen_fractions=True)

    sol0 = SolventModel(m0, device=device)
    sol1 = SolventModel(m1, device=device)
    sol_mix = SolventModel(mixed, device=device)

    mask0 = sol0.get_solvent_mask()
    mask1 = sol1.get_solvent_mask()
    mask_mix = sol_mix.get_solvent_mask()

    assert mask0.dtype == torch.bool
    assert mask_mix.dtype == sol_mix.log_k_solvent.dtype
    expected_mask = 0.3 * mask0.to(mask_mix.dtype) + 0.7 * mask1.to(mask_mix.dtype)
    assert torch.allclose(mask_mix, expected_mask, atol=1e-6)
    # Perturbed conformers genuinely produce intermediate fractional voxels
    assert bool(((mask_mix > 0.01) & (mask_mix < 0.99)).any())

    hkl = data.hkl[:500]
    fsol0 = sol0.get_rec_solvent(hkl)
    fsol1 = sol1.get_rec_solvent(hkl)
    fsol_mix = sol_mix.get_rec_solvent(hkl)
    expected_fsol = 0.3 * fsol0 + 0.7 * fsol1
    assert torch.allclose(fsol_mix, expected_fsol, rtol=1e-4, atol=1e-3)


@pytest.mark.unit
def test_mixed_model_identical_members_matches_single_model():
    """A MixedModel of identical conformers matches a single ModelFT solvent exactly."""
    device = torch.device("cpu")
    data, m0, m1 = _load_1daw_pair(device, shift=0.0)
    mixed = MixedModel([m0, m1], initial_fractions=[0.4, 0.6], frozen_fractions=True)

    sol_single = SolventModel(m0, device=device)
    sol_mix = SolventModel(mixed, device=device)
    sol_single.get_solvent_mask()
    sol_mix.get_solvent_mask()

    hkl = data.hkl[:500]
    assert torch.allclose(
        sol_mix.get_rec_solvent(hkl),
        sol_single.get_rec_solvent(hkl),
        rtol=1e-5,
        atol=1e-4,
    )


@pytest.mark.unit
def test_scaler_and_xray_target_work_directly_with_mixed_model():
    """Scaler(mixed_model, data) initializes, refines, updates solvent, and round-trips state_dict."""
    device = torch.device("cpu")
    data, m0, m1 = _load_1daw_pair(device, shift=0.8)
    mixed = MixedModel([m0, m1], initial_fractions=[0.5, 0.5], frozen_fractions=False)

    scaler = Scaler(mixed, data, device=device)
    scaler.initialize()
    metrics = scaler.refine_lbfgs(nsteps=1, max_iter=20)
    assert metrics["rwork"][-1] < 0.5

    xray = create_xray_target(data=data, model=mixed, scaler=scaler, mode="ml")
    loss = xray()
    assert torch.isfinite(loss)

    # Changing fractions and refreshing updates the fractional mask
    mask_before = scaler.solvent.solvent_mask.clone()
    with torch.no_grad():
        mixed.fraction_params.copy_(torch.tensor([2.0, 0.0], dtype=mixed.dtype_float, device=device))
    scaler.update_solvent()
    assert not torch.allclose(scaler.solvent.solvent_mask, mask_before)

    # Checkpoint round-trip
    saved = scaler.state_dict()
    reloaded = Scaler(mixed, data, device=device).initialize()
    reloaded.load_state_dict(saved)
    assert torch.allclose(reloaded.solvent.solvent_mask, scaler.solvent.solvent_mask)
