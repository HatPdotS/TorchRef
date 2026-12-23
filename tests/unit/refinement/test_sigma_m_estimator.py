"""``SigmaMEstimator.prepare``: when its tables are reused and when they are rebuilt."""

import numpy as np
import pytest
import torch

from torchref.config import get_float_dtype
from torchref.refinement.model_error_estimation.sigma_m import SigmaMEstimator

pytestmark = pytest.mark.unit


@pytest.fixture
def inputs():
    """Five float arrays: s_half_sq, sigma_obs, validity, A_iso, B_iso."""
    dtype = torch.zeros(0, dtype=get_float_dtype()).numpy().dtype
    A = np.array([[2.3, 1.0, 1.6, 0.9, 0.2], [3.0, 2.3, 1.5, 0.9, 0.3]], dtype=dtype)
    B = np.array(
        [[20.8, 10.2, 0.6, 51.7, 0.1], [13.3, 5.7, 0.3, 32.9, 0.1]], dtype=dtype
    )
    elements = np.array([0, 0, 1])
    return {
        "s_half_sq": np.linspace(0.001, 0.06, 50, dtype=dtype),
        "sigma_obs": np.full(50, 2.0, dtype=dtype),
        "validity": np.ones(50, dtype=bool),
        "A_iso": A[elements],
        "B_iso": B[elements],
    }


def _tensors(inputs):
    return {name: torch.from_numpy(value) for name, value in inputs.items()}


def _sigma_m_sq(tensors):
    fresh = SigmaMEstimator()
    fresh.prepare(**tensors)
    return fresh.sigma_m_sq(_b_iso())


def _b_iso():
    return torch.full((3,), 20.0, dtype=get_float_dtype())


def test_tables_are_reused_for_the_same_data_and_composition(inputs):
    """New but equal scattering parameters, as a model gathers them, are no change."""
    tensors = _tensors(inputs)
    estimator = SigmaMEstimator()
    estimator.prepare(**tensors)
    table = estimator.exp_table
    tensors.update(A_iso=tensors["A_iso"].clone(), B_iso=tensors["B_iso"].clone())
    estimator.prepare(**tensors)
    assert estimator.exp_table is table


@pytest.mark.parametrize(
    "name, edit",
    [
        ("A_iso", lambda a: a[::-1].copy()),
        ("sigma_obs", lambda a: a * 3),
        ("validity", lambda a: np.arange(len(a)) % 2 == 0),
    ],
)
def test_changed_input_at_the_old_address_rebuilds_the_tables(inputs, name, edit):
    """Two tensors over one NumPy buffer stand for an address the allocator reused."""
    tensors = _tensors(inputs)
    estimator = SigmaMEstimator()
    estimator.prepare(**tensors)
    address = tensors[name].data_ptr()

    inputs[name][:] = edit(inputs[name])
    tensors[name] = torch.from_numpy(inputs[name])
    assert tensors[name].data_ptr() == address
    estimator.prepare(**tensors)

    torch.testing.assert_close(estimator.sigma_m_sq(_b_iso()), _sigma_m_sq(tensors))
