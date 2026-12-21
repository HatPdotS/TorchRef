"""The twin scaler: the twin mixture as the last step of the scaler's forward pass.

Pinned on 6JZA (P6_2, law k,h,-l): at ``a = 0`` the output is the untwinned scaler's,
bit for bit; at ``a > 0`` its squared modulus is the twin mixture of the per-domain
intensities and its phase is domain 1's, down to ``F = 0``, where the gradient of the
modulus stays that of the exact mixture; batched input works; a reflection subset, a
forward before ``set_twin``, a fraction outside ``[0, 0.5]`` and a symmetry of the crystal
are refused, the last two without a change to the scaler; the law and fraction survive a
state round trip, also inside a parent module; and conversion keeps the object, so a
target holding the scaler sees the twin.
"""

import pytest
import torch

from torchref.base.reciprocal.twinning import twin_mix
from torchref.scaling import Scaler
from torchref.scaling.twin import CollectionTwinScaler, TwinScaler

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
def scaler(model_data):
    model, data = model_data
    s = Scaler(model, data)
    s.initialize()
    return s


def test_zero_fraction_is_the_untwinned_scaler(scaler, model_data):
    fcalc = model_data[0](model_data[1].hkl)
    with torch.no_grad():
        plain = scaler(fcalc)
        TwinScaler.convert(scaler).set_twin(LAW, 0.0)
        assert torch.equal(scaler(fcalc), plain)
        assert torch.equal(scaler.untwinned(fcalc), plain)


def test_mixture_and_phase(scaler, model_data):
    fcalc = model_data[0](model_data[1].hkl)
    idx = TwinScaler.convert(scaler).set_twin(LAW, 0.3).index
    with torch.no_grad():
        F_u, F_t = scaler.untwinned(fcalc), scaler(fcalc)
    I_u = F_u.abs() ** 2
    expected = twin_mix(I_u, idx, 0.3)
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
def test_weak_reflection_with_a_strong_mate(scaler, centric):
    """From the mean amplitude down to exactly 0 against an ordinary mate, the modulus
    and its gradient are those of the exact mixture, in float32."""
    a = 0.35
    # Fake a list of pairs (i, n - 1 - i) in place of the data's own.
    n = len(TwinScaler.convert(scaler).set_twin(LAW, a).index)
    idx = torch.arange(n - 1, -1, -1, device=scaler.twin_index.device)
    scaler.twin_index = idx.to(scaler.twin_index.dtype)
    g = torch.Generator().manual_seed(0)
    re, im = (100.0 * torch.randn(2, n, generator=g)).unbind()
    F = torch.complex(re, torch.zeros_like(im) if centric else im)
    F[: n // 2] *= torch.logspace(0, -12, n // 2)
    F[3] = 0.0
    F[5] = F[n - 1 - 5] = 0.0
    F = F.to(idx.device).requires_grad_(True)
    w = torch.randn(n, generator=g).to(idx.device)

    out = scaler._twin(F)
    (grad,) = torch.autograd.grad((w * out.abs()).sum(), F)
    amp, exact = _exact_modulus_gradient(F, idx, a, w)
    out, grad = out.detach().cpu(), grad.cpu()
    torch.testing.assert_close(out.abs().double(), amp, rtol=1e-6, atol=0)
    assert float((grad - exact).abs().max()) < 2e-3
    assert out[3] == out[3].abs() and grad[3] == 0
    assert out[5] == 0 and grad[5] == 0


def test_phase_derivative_reaches_complex_consumers():
    """A loss on the complex output differentiates the phase as well as the modulus."""
    s = TwinScaler()
    s.twin_index = torch.tensor([3, 2, 1, 0, 4])
    s.set_twin_fraction(0.3)
    g = torch.Generator().manual_seed(1)
    F = torch.randn(5, 2, generator=g, dtype=torch.float64)
    F = torch.view_as_complex(F).requires_grad_(True)
    assert torch.autograd.gradcheck(s._twin, (F,))


def test_batched_input(scaler, model_data):
    fcalc = model_data[0](model_data[1].hkl)
    TwinScaler.convert(scaler).set_twin(LAW, 0.2)
    with torch.no_grad():
        batch = scaler(torch.stack([fcalc, 2 * fcalc]))
        torch.testing.assert_close(batch[0], scaler(fcalc))
        torch.testing.assert_close(batch[1], scaler(2 * fcalc))


def test_refusals(scaler, model_data):
    fcalc = model_data[0](model_data[1].hkl)
    TwinScaler.convert(scaler)
    with pytest.raises(RuntimeError, match="set_twin"):
        scaler(fcalc)
    scaler.set_twin(LAW, 0.1)
    with pytest.raises(ValueError, match="full reflection list"):
        scaler._twin(fcalc[:-1])
    with pytest.raises(ValueError, match=r"\[0, 0.5\]"):
        scaler.set_twin_fraction(0.6)
    with pytest.raises(TypeError, match="converts a CollectionScaler"):
        CollectionTwinScaler.convert(scaler)


def test_refused_twin_changes_nothing(scaler):
    TwinScaler.convert(scaler)
    index = scaler.set_twin(LAW, 0.1).index
    for law, fraction in [("h,k,l", 0.2), ("-h,-k,l", 0.2), (LAW, 0.6), ("k,l", 0.2)]:
        with pytest.raises(ValueError):
            scaler.set_twin(law, fraction)
        assert (scaler.twin_law, scaler.twin_fraction) == (LAW, 0.1)
        assert scaler.twin_index is index


def test_state_loads_through_a_parent(scaler, model_data):
    model, data = model_data
    parent = torch.nn.ModuleDict({"s": TwinScaler.convert(scaler)})
    scaler.set_twin(LAW, 0.25)
    state = parent.state_dict()
    fresh = Scaler(model, data)
    fresh.initialize()
    TwinScaler.convert(fresh).set_twin(LAW, 0.0)
    torch.nn.ModuleDict({"s": fresh}).load_state_dict(state, strict=False)
    assert fresh.twin_fraction == 0.25
    assert state["s.twin_law"] == LAW


def test_state_round_trip(scaler, model_data):
    model, data = model_data
    TwinScaler.convert(scaler).set_twin(LAW, 0.25)
    state = scaler.state_dict()
    assert state["twin_law"] == LAW and state["twin_fraction"] == 0.25

    fresh = Scaler(model, data)
    fresh.initialize()
    TwinScaler.convert(fresh).load_state_dict(state)
    assert fresh.twin_fraction == 0.25
    fcalc = model(data.hkl)
    with torch.no_grad():
        torch.testing.assert_close(fresh(fcalc), scaler(fcalc))


def test_conversion_keeps_the_object(scaler, model_data):
    from torchref.refinement.targets.xray import create_xray_target

    model, data = model_data
    target = create_xray_target(data=data, model=model, scaler=scaler, mode="nll")
    with torch.no_grad():
        before = target.get_rfactor()
        TwinScaler.convert(scaler).set_twin(LAW, 0.4)
        after = target.get_rfactor()
    assert target._scaler is scaler
    assert after != before
