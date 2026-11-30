"""Tests for the sigma_A-weighted map coefficients and figure of merit."""

import numpy as np
import pytest
import torch
from scipy import special

from torchref.base.fourier.coefficients import (
    figure_of_merit,
    map_coefficients,
    weighted_map_coefficients,
)


@pytest.fixture
def reflections():
    """Amplitudes, complex F_calc and a centric flag for 200 reflections."""
    generator = torch.Generator().manual_seed(0)
    fobs = torch.rand(200, generator=generator) * 100 + 1
    fcalc = torch.polar(
        torch.rand(200, generator=generator) * 100 + 1,
        torch.rand(200, generator=generator) * 2 * torch.pi,
    )
    centric = torch.arange(200) % 4 == 0
    return fobs, fcalc, centric


def test_unit_weights_reduce_to_unweighted_maps(reflections):
    """With m = 1 and D = 1, acentric 2mFo-DFc is 2Fo-Fc and mFo-DFc is 2(Fo-Fc);
    centric 2mFo-DFc is Fo and mFo-DFc is Fo-Fc, on the model phase."""
    fobs, fcalc, centric = reflections
    ones = torch.ones_like(fobs)
    two_m, difference = weighted_map_coefficients(fobs, fcalc, ones, ones, centric)
    two_fo_fc, fo_fc = map_coefficients(fobs, fcalc)
    phase = torch.exp(1j * torch.angle(fcalc))
    acentric = ~centric
    torch.testing.assert_close(two_m[acentric], two_fo_fc[acentric])
    torch.testing.assert_close(difference[acentric], 2 * fo_fc[acentric])
    torch.testing.assert_close(two_m[centric], (fobs * phase)[centric])
    torch.testing.assert_close(difference[centric], fo_fc[centric])


def test_weighted_maps_differ_by_the_dfc_map(reflections):
    """2mFo-DFc minus mFo-DFc is D F_calc for every reflection."""
    fobs, fcalc, centric = reflections
    generator = torch.Generator().manual_seed(1)
    fom = torch.rand(200, generator=generator)
    d = torch.rand(200, generator=generator) + 0.5
    two_m, difference = weighted_map_coefficients(fobs, fcalc, fom, d, centric)
    torch.testing.assert_close(two_m - difference, d * fcalc)


def test_unobserved_reflections_are_missing(reflections):
    """Unobserved reflections are NaN in both weighted coefficients."""
    fobs, fcalc, centric = reflections
    observed = torch.arange(200) % 3 != 0
    ones = torch.ones_like(fobs)
    two_m, difference = weighted_map_coefficients(
        fobs, fcalc, ones, ones, centric, observed=observed
    )
    assert (
        torch.isnan(two_m[~observed]).all() and torch.isnan(difference[~observed]).all()
    )
    assert torch.isfinite(two_m[observed]).all()


def test_figure_of_merit_is_the_bessel_ratio_and_tanh():
    """Acentric m = I1(X)/I0(X), centric m = tanh(X/2), X = 2 Fo alpha |Fc| / (eps beta)."""
    fobs = torch.tensor([10.0, 30.0, 50.0, 10.0, 30.0])
    fcalc = torch.tensor([12.0, 25.0, 60.0, 12.0, 25.0])
    alpha = torch.tensor([0.9, 0.8, 0.7, 0.9, 0.8])
    beta = torch.tensor([400.0, 900.0, 2500.0, 400.0, 900.0])
    epsilon = torch.tensor([1.0, 2.0, 1.0, 1.0, 2.0])
    centric = torch.tensor([False, False, False, True, True])
    fom = figure_of_merit(fobs, fcalc, alpha, beta, epsilon, centric)
    x = (2 * fobs * alpha * fcalc / (epsilon * beta)).double().numpy()
    expected = np.where(centric.numpy(), np.tanh(x / 2), special.i1(x) / special.i0(x))
    np.testing.assert_allclose(fom.numpy(), expected, rtol=1e-5)


def test_figure_of_merit_stays_finite_for_strong_agreement():
    """Large X, where I0 and I1 overflow float32, gives m just below 1, not NaN."""
    fobs = torch.tensor([1.0e4, 1.0e4])
    fom = figure_of_merit(
        fobs,
        fobs,
        torch.ones(2),
        torch.ones(2),
        torch.ones(2),
        torch.tensor([False, True]),
    )
    assert torch.isfinite(fom).all()
    assert ((fom > 0.99) & (fom <= 1.0)).all()
