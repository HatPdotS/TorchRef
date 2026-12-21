"""BabinetScaler: one multiplicative bulk-solvent factor, on every path, that fits.

Pinned on 1DAW: the factor is in ``forward``, ``multiplicative_scale`` and the seed of
the overall scale alike; full, batched and masked inputs agree; L-BFGS recovers known
``k_sol`` and ``B_sol`` and is not trapped at a bound; a mask solvent is refused.
"""

from pathlib import Path

import pytest
import torch

from torchref.config import get_float_dtype
from torchref.io import ReflectionData
from torchref.model import ModelFT
from torchref.scaling import BabinetScaler, ScalerBase
from torchref.scaling.babinet_scaler import B_BABINET_BOUNDS, K_BABINET_BOUNDS

_FILES = Path(__file__).resolve().parents[2] / "files"
_CPU = torch.device("cpu")


def _load(device):
    data = ReflectionData(device=device).load_mtz(str(_FILES / "mtz" / "1DAW.mtz"))
    model = ModelFT(max_res=data.d_min, device=device).load_pdb(
        str(_FILES / "pdb" / "1DAW.pdb")
    )
    with torch.no_grad():
        return data, data.structure_factors(model)


@pytest.fixture(scope="module")
def daw():
    """1DAW data and ``F_calc`` on the CPU; tests must not modify either."""
    return _load(_CPU)


def _fcalc_with_babinet(data, fcalc, k_sol, b_sol, scale=3.0):
    """``F_calc`` for which ``F_obs`` follows the Babinet form exactly."""
    s_half_sq = ScalerBase(data=data, device=_CPU)._s_half_sq
    factor = 1.0 - k_sol * torch.exp(-b_sol * s_half_sq)
    phase = fcalc / fcalc.abs().clamp(min=1e-6)
    return phase * data.get_corrected_data()[0] / (scale * factor)


def _set_babinet(scaler, raw_k, raw_b):
    with torch.no_grad():
        scaler.raw_k_babinet.fill_(raw_k)
        scaler.raw_b_babinet.fill_(raw_b)


@pytest.mark.unit
def test_parameters_stay_inside_their_bounds_with_a_gradient():
    scaler = BabinetScaler(k_babinet_init=0.4, b_babinet_init=50.0, device=_CPU)
    assert scaler.k_babinet().item() == pytest.approx(0.4, rel=1e-5)
    assert scaler.b_babinet().item() == pytest.approx(50.0, rel=1e-5)

    for raw in (-50.0, 50.0):
        _set_babinet(scaler, raw, raw)
        for value, (lo, hi), parameter in (
            (scaler.k_babinet(), K_BABINET_BOUNDS, scaler.raw_k_babinet),
            (scaler.b_babinet(), B_BABINET_BOUNDS, scaler.raw_b_babinet),
        ):
            assert lo * (1 - 1e-5) <= value.item() <= hi * (1 + 1e-5)
            (slope,) = torch.autograd.grad(value, parameter)
            assert slope > 0

    # Far out, float32 must saturate at the bound rather than overflow.
    _set_babinet(scaler, 1e30, 1e30)
    assert scaler.k_babinet().item() == pytest.approx(K_BABINET_BOUNDS[1], rel=1e-5)
    assert scaler.b_babinet().item() == pytest.approx(B_BABINET_BOUNDS[1], rel=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize(
    "init",
    [
        {"k_babinet_init": 0.0},
        {"k_babinet_init": 1.0},
        {"k_babinet_init": 1.5},
        {"b_babinet_init": 0.5},
        {"b_babinet_init": 500.0},
        {"b_babinet_init": float("nan")},
    ],
)
def test_initial_values_outside_the_bounds_are_rejected(init):
    with pytest.raises(ValueError, match="strictly between"):
        BabinetScaler(device=_CPU, **init)


@pytest.mark.unit
def test_factor_uses_half_the_scattering_vector_length(daw):
    """``B_sol`` multiplies ``(sin(theta)/lambda)^2 = 1/(4 d^2)``."""
    data, _ = daw
    scaler = BabinetScaler(
        data=data, k_babinet_init=0.8, b_babinet_init=150.0, device=_CPU
    )
    d = 1.0 / torch.linalg.norm(scaler.s, dim=1)
    expected = 1.0 - 0.8 * torch.exp(-150.0 / (4.0 * d**2))
    assert torch.allclose(scaler.babinet_factor().detach(), expected, atol=1e-5)
    assert d.min().item() == pytest.approx(float(data.d_min), abs=0.02)


@pytest.mark.unit
def test_forward_paths_agree(any_device):
    """Full, batched and masked inputs, and ``multiplicative_scale``, all agree."""
    data, fcalc = _load(any_device)
    scaler = BabinetScaler(data=data, device=any_device).initialize(fcalc)
    with torch.no_grad():
        scaler.U.copy_(torch.linspace(-0.02, 0.03, 6))
        full = scaler(fcalc)
        plain = ScalerBase.forward(scaler, fcalc)
        assert torch.allclose(full, plain * scaler.babinet_factor(), rtol=1e-5)
        assert not torch.allclose(full, plain, rtol=1e-2)

        factor = scaler.multiplicative_scale()
        assert not factor.requires_grad
        assert torch.allclose(full, factor * fcalc, rtol=1e-5)

        batch = scaler(torch.stack([fcalc, 2.0 * fcalc]))
        assert torch.allclose(batch, torch.stack([full, 2.0 * full]), rtol=1e-5)

        # A mask that selects everything gives the full length, hence the full path.
        everything = torch.ones_like(data.masks(), dtype=torch.bool)
        assert torch.equal(scaler(fcalc[everything]), full)

        everything[::3] = False
        data.masks["every_third"] = everything
        mask = data.masks().to(torch.bool)
        assert 0 < int(mask.sum()) < len(mask)
        assert torch.allclose(scaler(fcalc[mask]), full[mask], rtol=1e-5)
        batch = scaler(torch.stack([fcalc, 2.0 * fcalc])[:, mask])
        assert torch.allclose(
            batch, torch.stack([full, 2.0 * full])[:, mask], rtol=1e-5
        )


@pytest.mark.unit
def test_uninitialised_forward_matches_multiplicative_scale(daw):
    data, fcalc = daw
    scaler = BabinetScaler(data=data, device=_CPU)
    with torch.no_grad():
        expected = scaler.babinet_factor() * fcalc
        assert torch.allclose(scaler(fcalc), expected, rtol=1e-5)
        assert torch.allclose(scaler.multiplicative_scale() * fcalc, expected)


@pytest.mark.unit
def test_overall_scale_is_seeded_with_the_babinet_factor(daw):
    """Data that already follow the starting ``k_sol``/``B_sol`` need no fit."""
    data, fcalc = daw
    fcalc = _fcalc_with_babinet(data, fcalc, k_sol=0.75, b_sol=200.0)
    scaler = BabinetScaler(data=data, device=_CPU).initialize(fcalc)
    assert scaler.get_scale() == pytest.approx(3.0, rel=1e-3)
    fobs = data.get_corrected_data()[0]
    assert torch.allclose(scaler(fcalc).abs().detach(), fobs, rtol=2e-3)


@pytest.mark.unit
@pytest.mark.parametrize("k_sol, b_sol", [(0.5, 80.0), (0.9, 350.0)])
def test_fit_recovers_known_solvent_parameters(daw, k_sol, b_sol):
    data, fcalc = daw
    fcalc = _fcalc_with_babinet(data, fcalc, k_sol, b_sol)
    scaler = BabinetScaler(data=data, device=_CPU).initialize(fcalc)
    scaler.refine_lbfgs(fcalc)
    assert scaler.k_babinet().item() == pytest.approx(k_sol, rel=0.02)
    assert scaler.b_babinet().item() == pytest.approx(b_sol, rel=0.02)


@pytest.mark.unit
def test_refit_leaves_a_bound(daw):
    """The deposited 1DAW model drives ``k_sol`` to 1; a refit of the same scaler
    against an ``F_calc`` with an interior optimum must still reach it."""
    data, fcalc = daw
    scaler = BabinetScaler(data=data, device=_CPU).initialize(fcalc)
    scaler.refine_lbfgs(fcalc)
    assert scaler.k_babinet().item() > 0.99

    scaler.refine_lbfgs(_fcalc_with_babinet(data, fcalc, k_sol=0.8, b_sol=200.0))
    assert scaler.k_babinet().item() == pytest.approx(0.8, rel=0.02)
    assert scaler.b_babinet().item() == pytest.approx(200.0, rel=0.02)


@pytest.mark.unit
def test_fit_improves_on_no_solvent(daw):
    data, fcalc = daw
    plain = ScalerBase(data=data, n_iso_coeff=1, device=_CPU)
    plain.initialize(fcalc)
    plain = plain.refine_lbfgs(fcalc)
    babinet = BabinetScaler(data=data, device=_CPU).initialize(fcalc)
    babinet = babinet.refine_lbfgs(fcalc)
    for r_factor in ("rwork", "rfree"):
        assert babinet[r_factor][-1] < plain[r_factor][-1] - 0.05


@pytest.mark.unit
def test_mask_solvent_is_refused(daw):
    data, fcalc = daw
    scaler = BabinetScaler(data=data, device=_CPU).initialize(fcalc)
    with pytest.raises(NotImplementedError, match="counted twice"):
        scaler.set_solvent_model(object())
    with pytest.raises(NotImplementedError, match="counted twice"):
        scaler(fcalc, f_sol_override=torch.zeros_like(fcalc))


@pytest.mark.unit
def test_shell_set_data_and_checkpoint_round_trip(daw, tmp_path):
    data, fcalc = daw
    scaler = BabinetScaler(device=_CPU)
    with pytest.raises(RuntimeError, match="set_data"):
        scaler(fcalc)
    scaler.set_data(data)
    scaler.initialize(fcalc)
    scaler.refine_lbfgs(fcalc, nsteps=1, max_iter=20)
    scaler.save_state(str(tmp_path / "scaler.pt"))

    restored = BabinetScaler(data=data, device=_CPU).initialize(fcalc)
    assert not torch.allclose(restored(fcalc), scaler(fcalc), rtol=1e-3)
    restored.load_state(str(tmp_path / "scaler.pt"))
    assert torch.equal(restored(fcalc), scaler(fcalc))


@pytest.mark.unit
def test_moves_with_its_parameters(any_device):
    data, fcalc = _load(_CPU)
    scaler = BabinetScaler(data=data, device=_CPU).initialize(fcalc)
    expected = scaler(fcalc).detach()
    scaler.to(any_device)
    moved = scaler(fcalc.to(any_device))
    assert moved.device.type == torch.device(any_device).type
    assert moved.real.dtype == get_float_dtype()
    assert torch.allclose(moved.detach().cpu(), expected, rtol=1e-4)
