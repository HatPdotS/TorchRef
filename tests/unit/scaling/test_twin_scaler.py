"""The twin scaler: the twin mixture as the last step of the scaler's forward pass.

Pinned on 6JZA (P6_2, law k,h,-l): at ``a = 0`` the output is the untwinned scaler's,
bit for bit; at ``a > 0`` its squared modulus is the twin mixture of the per-domain
intensities and its phase is domain 1's, down to ``F = 0``, where the gradient of the
modulus stays that of the exact mixture; batched input works; a reflection subset, a
fraction outside ``[0, 0.5]`` and a law that cannot twin the data are refused; the
fraction survives a state round trip, also inside a parent module, and a state of
another law does not load; the fraction estimate is applied to the scaler unless the data are in
the law's other setting.
"""

import pytest
import torch

from torchref.base.reciprocal.twinning import twin_mix, twin_structure_factors
from torchref.scaling import Scaler, TwinScaler

pytestmark = pytest.mark.unit

LAW = "k,h,-l"


@pytest.fixture(scope="module")
def model_data():
    from torchref import ROOT_TORCHREF, read_pdb
    from torchref.io import ReflectionData

    data = ReflectionData()
    data.load_mtz(f"{ROOT_TORCHREF}/tests/files/mtz/6JZA.mtz")
    model = read_pdb(f"{ROOT_TORCHREF}/tests/files/pdb/6JZA_af.pdb")
    return model, data


@pytest.fixture
def twin(model_data):
    """``twin(a)``: an initialized twin scaler of fraction ``a``."""

    def build(fraction, law=LAW):
        s = TwinScaler(*model_data, twin_law=law, twin_fraction=fraction)
        s.initialize()
        return s

    return build


def test_zero_fraction_is_the_untwinned_scaler(twin, model_data):
    fcalc = model_data[0](model_data[1].hkl)
    plain = Scaler(*model_data)
    plain.initialize()
    scaler = twin(0.0)
    scaler.load_state_dict(plain.state_dict())
    with torch.no_grad():
        assert torch.equal(scaler(fcalc), plain(fcalc))
        assert torch.equal(scaler.untwinned(fcalc), plain(fcalc))


def test_mixture_and_phase(twin, model_data):
    fcalc = model_data[0](model_data[1].hkl)
    scaler = twin(0.3)
    with torch.no_grad():
        F_u, F_t = scaler.untwinned(fcalc), scaler(fcalc)
    expected = twin_mix(F_u.abs() ** 2, scaler.twin_index, 0.3)
    torch.testing.assert_close(F_t.abs() ** 2, expected, rtol=1e-5, atol=0)
    cross = F_t * F_u.conj()
    assert float((cross.imag.abs() / cross.abs()).max()) < 1e-5
    assert bool((cross.real > 0).all())


def _exact_modulus_gradient(F, idx, a, w):
    """``|F_twinned|`` and ``d sum(w |F_twinned|) / dF`` in closed form, in float64."""
    F, w, idx = F.detach().cpu().to(torch.complex128), w.cpu().double(), idx.cpu()
    amp = torch.sqrt((1 - a) * F.abs() ** 2 + a * F[idx].abs() ** 2)
    inv = torch.where(amp > 0, 1.0 / amp, torch.zeros_like(amp))
    # idx is an involution, so the row that reads F as its mate is idx itself.
    return amp, F * ((1 - a) * w * inv + a * (w * inv)[idx])


@pytest.mark.parametrize("centric", [False, True])
def test_weak_reflection_with_a_strong_mate(centric):
    """From the mean amplitude down to exactly 0 against an ordinary mate, the modulus
    and its gradient are those of the exact mixture, in float32."""
    from torchref.config import get_default_device, get_int_dtype

    a, n, device = 0.35, 3000, get_default_device()
    idx = torch.arange(n - 1, -1, -1, device=device, dtype=get_int_dtype())
    g = torch.Generator().manual_seed(0)
    re, im = (100.0 * torch.randn(2, n, generator=g)).unbind()
    F = torch.complex(re, torch.zeros_like(im) if centric else im)
    F[: n // 2] *= torch.logspace(0, -12, n // 2)
    F[3] = 0.0
    F[5] = F[n - 1 - 5] = 0.0
    F = F.to(device).requires_grad_(True)
    w = torch.randn(n, generator=g).to(device)

    out = twin_structure_factors(F, idx, a)
    (grad,) = torch.autograd.grad((w * out.abs()).sum(), F)
    amp, exact = _exact_modulus_gradient(F, idx, a, w)
    out, grad = out.detach().cpu(), grad.cpu()
    torch.testing.assert_close(out.abs().double(), amp, rtol=1e-6, atol=0)
    assert float((grad - exact).abs().max()) < 2e-3
    assert out[3] == out[3].abs() and grad[3] == 0
    assert out[5] == 0 and grad[5] == 0


def test_phase_derivative_reaches_complex_consumers():
    """A loss on the complex output differentiates the phase as well as the modulus."""
    idx = torch.tensor([3, 2, 1, 0, 4])
    g = torch.Generator().manual_seed(1)
    F = torch.randn(5, 2, generator=g, dtype=torch.float64)
    F = torch.view_as_complex(F).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda x: twin_structure_factors(x, idx, 0.3), (F,))


def test_batched_input(twin, model_data):
    fcalc = model_data[0](model_data[1].hkl)
    scaler = twin(0.2)
    with torch.no_grad():
        batch = scaler(torch.stack([fcalc, 2 * fcalc]))
        torch.testing.assert_close(batch[0], scaler(fcalc))
        torch.testing.assert_close(batch[1], scaler(2 * fcalc))


@pytest.mark.parametrize(
    "law, fraction, match",
    [
        ("h,k,l", 0.2, "not a twin law"),
        ("-h,-k,l", 0.2, "not a twin law"),
        ("k,l", 0.2, "three"),
        (LAW, 0.6, r"\[0, 0.5\]"),
    ],
)
def test_construction_refusals(model_data, law, fraction, match):
    with pytest.raises(ValueError, match=match):
        TwinScaler(*model_data, twin_law=law, twin_fraction=fraction)


def test_law_is_fixed_and_fraction_is_checked(twin, model_data):
    scaler = twin(0.1)
    with pytest.raises(AttributeError):
        scaler.twin_law = "h,k,-l"
    with pytest.raises(ValueError, match=r"\[0, 0.5\]"):
        scaler.twin_fraction = 0.6
    assert (scaler.twin_law, scaler.twin_fraction) == (LAW, 0.1)
    F = model_data[0](model_data[1].hkl)
    with pytest.raises(ValueError, match="full reflection list"):
        twin_structure_factors(F[:-1], scaler.twin_index, 0.1)


def test_state_round_trip(twin, model_data):
    scaler = twin(0.25)
    state = scaler.state_dict()
    assert state["twin_law"] == LAW and state["twin_fraction"] == 0.25
    fresh = twin(0.0)
    fresh.load_state_dict(state)
    assert fresh.twin_fraction == 0.25
    fcalc = model_data[0](model_data[1].hkl)
    with torch.no_grad():
        torch.testing.assert_close(fresh(fcalc), scaler(fcalc))


def test_state_loads_through_a_parent(twin):
    state = torch.nn.ModuleDict({"s": twin(0.25)}).state_dict()
    assert state["s.twin_law"] == LAW
    fresh = twin(0.0)
    torch.nn.ModuleDict({"s": fresh}).load_state_dict(state, strict=False)
    assert fresh.twin_fraction == 0.25


def test_state_of_another_law_does_not_load(twin):
    state = twin(0.25).state_dict()
    state["twin_law"] = "h,k,-l"
    fresh = twin(0.1)
    with pytest.raises(RuntimeError, match="twin law"):
        fresh.load_state_dict(state)
    assert (fresh.twin_law, fresh.twin_fraction) == (LAW, 0.1)


def test_fraction_estimate_is_applied(twin, monkeypatch):
    from torchref.refinement.model_error_estimation import twin_fraction

    scaler = twin(0.4)
    est = scaler.refine_twin_fraction()
    assert scaler.twin_fraction == est.twin_fraction != 0.4

    scaler.twin_fraction = 0.2
    flagged = twin_fraction.TwinFractionEstimate(0.5, float("nan"), 1, True)
    monkeypatch.setattr(
        twin_fraction, "estimate_twin_fraction", lambda *a, **k: flagged
    )
    assert scaler.refine_twin_fraction() is flagged
    assert scaler.twin_fraction == 0.2
