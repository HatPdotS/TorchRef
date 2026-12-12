"""The twin scaler: the twin mixture as the last step of the scaler's forward pass.

Pinned on 6JZA (P6_2, law k,h,-l): at ``a = 0`` the output is the untwinned scaler's,
bit for bit; at ``a > 0`` its squared modulus is the twin mixture of the per-domain
intensities and its phase is domain 1's; batched input works; a reflection subset, a
forward before ``set_twin`` and a fraction outside ``[0, 0.5]`` are refused; the law and
fraction survive a state round trip; and conversion keeps the object, so a target
holding the scaler sees the twin.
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
    strong = I_u > 0.1 * I_u.mean()
    torch.testing.assert_close(
        F_t.abs()[strong] ** 2, expected[strong], rtol=3e-5, atol=0
    )
    torch.testing.assert_close(torch.angle(F_t[strong]), torch.angle(F_u[strong]))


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
