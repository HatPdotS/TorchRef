"""Regression guards for the intensity ML kernel (``xray_ml_intensity``).

These pin the quadrature accuracy the window search and ``N_QUAD`` were chosen for,
the normalisation and the limits that tie the kernel to the closed forms it has to
reduce to, and the float32 behaviour.
"""

import math

import numpy as np
import pytest
import torch

from torchref.base.targets import xray_ml_intensity as K
from torchref.base.targets.xray_likelihoods import rice_marginal_per_refl

DT = torch.float64
LOG_2PI = math.log(2.0 * math.pi)


def _t(*vals):
    return [torch.as_tensor(np.asarray(v, dtype=np.float64), dtype=DT) for v in vals]


def _log_prior(t, Fc, S, centric):
    """Textbook ``log p_m(t)``: Rice (acentric) or folded normal (centric).

    Written as the three-term sum the kernel avoids, which is exact enough in
    float64 and keeps this reference independent of the kernel's rearrangement.
    """
    if centric:
        y = t * Fc / S
        log_cosh = y + torch.log1p(torch.exp(-2.0 * y)) - math.log(2.0)
        return (
            0.5 * torch.log(2.0 / (math.pi * S))
            - (t * t + Fc * Fc) / (2 * S)
            + log_cosh
        )
    x = 2.0 * t * Fc / S
    return (
        torch.log(2.0 * t / S)
        - (t * t + Fc * Fc) / S
        + torch.log(torch.special.i0e(x))
        + x
    )


def _log_integrand(t, I, sig, Fc, S, centric):
    z = (I - t * t) / sig
    return _log_prior(t, Fc, S, centric) - 0.5 * z * z - 0.5 * LOG_2PI - torch.log(sig)


def _reference(I, sig, Fc, S, centric):
    """Brute-force ``-log int_0^inf p_m(t) N(I; t**2, sig) dt`` in float64.

    Uses nothing from the kernel: the integrand is unimodal in ``t``, so a sampled
    maximum is adjacent to the true one and three rounds of "keep the grid points
    within 95 of the sampled maximum, plus one step each side" shrink ``[0, U]``
    onto the peak however narrow it is. A 200-panel x 16-node Gauss-Legendre rule
    then integrates that window.
    """
    I, sig, Fc, S = (v.reshape(-1, 1) for v in (I, sig, Fc, S))
    top = torch.maximum(torch.maximum(Fc, torch.sqrt(S)), torch.sqrt(I.clamp(min=0)))
    lo, hi = torch.zeros_like(top), 60.0 * top
    u = torch.linspace(0.0, 1.0, 4001, dtype=DT).reshape(1, -1)
    for _ in range(3):
        t = lo + (hi - lo) * u
        f = _log_integrand(t, I, sig, Fc, S, centric)
        f = torch.where(torch.isnan(f), torch.full_like(f, -math.inf), f)
        keep = f > f.max(dim=1, keepdim=True).values - 95.0
        idx = torch.arange(u.numel()).reshape(1, -1)
        first = torch.where(keep, idx, u.numel()).min(dim=1, keepdim=True).values
        last = torch.where(keep, idx, -1).max(dim=1, keepdim=True).values
        lo, hi = (
            t.gather(1, (first - 1).clamp(min=0)),
            t.gather(1, (last + 1).clamp(max=u.numel() - 1)),
        )
    x, w = np.polynomial.legendre.leggauss(16)
    x, w = _t(x, w)
    edges = lo + (hi - lo) * torch.linspace(0.0, 1.0, 201, dtype=DT).reshape(1, -1)
    h = 0.5 * (edges[:, 1:] - edges[:, :-1])
    m = 0.5 * (edges[:, 1:] + edges[:, :-1])
    tt = (m[:, :, None] + h[:, :, None] * x).reshape(I.shape[0], -1)
    ww = (h[:, :, None] * w).reshape(I.shape[0], -1)
    return -torch.logsumexp(
        _log_integrand(tt, I, sig, Fc, S, centric) + torch.log(ww), dim=1
    )


def _sweep(n, seed=0):
    """Random reflections spanning the regimes a refinement meets and the ones it
    should not: model error from 1e-2 to 1e2 of ``F_calc**2``, ``I/sigma`` from
    deeply negative to 300, measurements far out in either tail of the model."""
    rng = np.random.default_rng(seed)
    S = 10 ** rng.uniform(-1, 3, n)
    Fc = np.sqrt(S) * 10 ** rng.uniform(-2, 2, n)
    kind = rng.integers(0, 4, n)
    I_true = np.where(
        kind == 0,
        Fc**2 + S * rng.exponential(1, n),
        Fc**2 * 10 ** rng.uniform(-2, 2, n),
    )
    I_true = np.where(kind == 3, S * 10 ** rng.uniform(-3, 1, n), I_true)
    sig = np.maximum(I_true, S) * 10 ** rng.uniform(-2.5, 1, n)
    I = I_true + sig * rng.normal(0, 1.5, n)
    I = np.where(kind == 2, -np.abs(I), I)
    return _t(I, sig, Fc, S)


def _nll(I, sig, Fc, S, centric, **kw):
    f = K.centric_intensity_nll if centric else K.acentric_intensity_nll
    return f(I, sig, Fc, S, **kw)


# ---------------------------------------------------------------------------
# accuracy against the brute-force reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("centric", [False, True])
def test_default_quadrature_matches_a_brute_force_reference(centric):
    """The default node count and window hold 5e-7 absolute over the whole sweep,
    and the error falls away with more nodes -- so it is quadrature error on a
    window that covers the mass, not a truncated or misplaced window."""
    I, sig, Fc, S = _sweep(600)
    ref = _reference(I, sig, Fc, S, centric)
    assert torch.isfinite(ref).all()

    err = (_nll(I, sig, Fc, S, centric) - ref).abs().max().item()
    assert err < 5e-7, err
    err_fine = (_nll(I, sig, Fc, S, centric, n_quad=64) - ref).abs().max().item()
    assert err_fine < 1e-9, err_fine


@pytest.mark.parametrize("centric", [False, True])
def test_flat_topped_peak_is_covered(centric):
    """Where the model and the measurement cancel each other's curvature at the
    mode the peak is quartic, and a window sized from that curvature alone would be
    unbounded. The level-set window must still enclose it."""
    S = torch.tensor([1.0, 4.0, 0.25], dtype=DT)
    sig = torch.tensor([2.0, 3.0, 1.0], dtype=DT)
    # rho'(0) = 0 for F_calc = 0: acentric at I = sigma^2/Sigma, centric at half that.
    I = sig**2 / S * (0.5 if centric else 1.0)
    Fc = torch.zeros(3, dtype=DT)
    ref = _reference(I, sig, Fc, S, centric)
    assert (_nll(I, sig, Fc, S, centric) - ref).abs().max().item() < 5e-7


# ---------------------------------------------------------------------------
# closed forms and limits
# ---------------------------------------------------------------------------


def test_acentric_without_a_model_is_the_exponentially_modified_gaussian():
    """``F_calc = 0`` makes the true intensity exponential with mean ``Sigma``; its
    convolution with the Gaussian error has a closed form, negative ``I_obs``
    included."""
    S = torch.tensor([0.5, 1.0, 7.0, 30.0], dtype=DT).repeat_interleave(6)
    sig = torch.tensor([0.1, 1.0, 5.0, 0.3, 2.0, 40.0], dtype=DT).repeat(4)
    I = sig * torch.tensor([-4.0, -1.0, 0.0, 0.7, 3.0, 9.0], dtype=DT).roll(2).repeat(4)
    lam = 1.0 / S
    exact = -(
        torch.log(lam)
        + 0.5 * (lam * sig) ** 2
        - lam * I
        + torch.special.log_ndtr((I - lam * sig * sig) / sig)
    )
    got = K.acentric_intensity_nll(I, sig, torch.zeros_like(I), S)
    assert (got - exact).abs().max().item() < 5e-7


@pytest.mark.parametrize("centric", [False, True])
def test_density_integrates_to_one_over_the_observation(centric):
    """``exp(-NLL)`` is a density in ``I_obs``: every constant and the Jacobian are
    in place only if it integrates to one, for a null, a weak and a strong model."""
    for Fc, S, sig in (
        (0.0, 1.0, 0.3),
        (2.0, 1.0, 1.0),
        (5.0, 0.5, 3.0),
        (1.0, 4.0, 0.5),
    ):
        hi = (Fc + 9.0 * math.sqrt(S)) ** 2 + 12.0 * sig
        I = torch.linspace(-12.0 * sig, hi, 40001, dtype=DT)
        full = torch.full_like(I, 1.0)
        p = torch.exp(-_nll(I, sig * full, Fc * full, S * full, centric))
        assert torch.trapezoid(p, I).item() == pytest.approx(1.0, abs=2e-6)


@pytest.mark.parametrize("centric", [False, True])
def test_precise_measurement_reduces_to_the_density_of_the_true_intensity(centric):
    """As ``sigma_I -> 0`` the Gaussian becomes a delta and the result is the model
    density of ``t`` at ``sqrt(I_obs)`` over the Jacobian ``2 sqrt(I_obs)``."""
    Fc = torch.tensor([0.3, 2.0, 6.0, 6.0], dtype=DT)
    S = torch.tensor([1.0, 1.0, 0.5, 4.0], dtype=DT)
    I = torch.tensor([0.8, 5.0, 30.0, 50.0], dtype=DT)
    t = torch.sqrt(I)
    limit = -(_log_prior(t, Fc, S, centric) - torch.log(2.0 * t))
    got = _nll(I, 1e-4 * I, Fc, S, centric)
    assert (got - limit).abs().max().item() < 1e-5


def test_strong_reflection_agrees_with_the_amplitude_form():
    """For ``I >> sigma_I`` an intensity error is an amplitude error
    ``sigma_I / 2F``, so the two marginal likelihoods differ by the Jacobian
    ``log 2F`` up to a term of first order in ``sigma_F / F``. Ties this kernel to
    ``ml_full``'s."""
    F = torch.tensor([40.0, 55.0, 80.0, 120.0], dtype=DT)
    Fc = torch.tensor([38.0, 60.0, 77.0, 118.0], dtype=DT)
    S = torch.tensor([9.0, 30.0, 16.0, 4.0], dtype=DT)
    for rel in (1.0 / 400.0, 1.0 / 4000.0):
        sF = rel * F
        for centric in (False, True):
            flags = torch.full((4,), centric, dtype=torch.bool)
            amp = rice_marginal_per_refl(F, Fc, S, sF, flags)
            inten = K.ml_intensity_nll_per_refl(F * F, 2.0 * F * sF, Fc, S, flags)
            assert (inten - amp - torch.log(2.0 * F)).abs().max().item() < rel


@pytest.mark.parametrize("centric", [False, True])
def test_scale_equivariance(centric):
    """Putting the data on another scale ``lam`` shifts every NLL by ``2 log lam``
    and changes nothing else, so the target ranks models the same on any scale."""
    I, sig, Fc, S = _sweep(200, seed=3)
    base = _nll(I, sig, Fc, S, centric)
    for lam in (1e-2, 7.0, 3e2):
        scaled = _nll(lam**2 * I, lam**2 * sig, lam * Fc, lam**2 * S, centric)
        assert (scaled - base - 2.0 * math.log(lam)).abs().max().item() < 5e-7


# ---------------------------------------------------------------------------
# gradients
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("centric", [False, True])
def test_gradient_matches_finite_differences_of_the_reference(centric):
    """The window is detached, so autograd differentiates the integrand only; that
    must still be the derivative of the integral, with respect to both the model
    amplitude and the model-error variance."""
    I, sig, Fc, S = _sweep(120, seed=5)
    Fc = Fc.clone().requires_grad_(True)
    S = S.clone().requires_grad_(True)
    gF, gS = torch.autograd.grad(_nll(I, sig, Fc, S, centric).sum(), (Fc, S))
    Fc, S = Fc.detach(), S.detach()

    hF, hS = 1e-5 * (Fc + torch.sqrt(S)), 1e-5 * S
    fdF = (
        _reference(I, sig, Fc + hF, S, centric)
        - _reference(I, sig, Fc - hF, S, centric)
    ) / (2 * hF)
    fdS = (
        _reference(I, sig, Fc, S + hS, centric)
        - _reference(I, sig, Fc, S - hS, centric)
    ) / (2 * hS)
    # Relative to each derivative's natural scale: 1/sqrt(Sigma) and 1/Sigma.
    assert ((gF - fdF).abs() * torch.sqrt(S)).max().item() < 1e-5
    assert ((gS - fdS).abs() * S).max().item() < 1e-5


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gradients_are_finite_at_the_degenerate_corners(dtype):
    """Zero model amplitude, zero and negative intensity, a measurement with no stated
    error and a model with none, in both parities, all reach the optimiser as finite
    numbers."""
    I = torch.tensor([0.0, -3.0, 4.0, 0.0, 25.0, 25.0, 1e-12], dtype=dtype)
    sig = torch.tensor([1.0, 1.0, 0.0, 0.0, 1e-9, 1e-9, 2.0], dtype=dtype)
    Fc = torch.tensor([0.0, 0.0, 2.0, 0.0, 5.0, 5.0, 3.0], dtype=dtype)
    S = torch.tensor([1.0, 2.0, 1.0, 1.0, 1e-30, 1e-30, 1.0], dtype=dtype)
    Fc.requires_grad_()
    S.requires_grad_()
    flags = torch.tensor([False, True, False, True, False, True, True])
    out = K.ml_intensity_nll_per_refl(I, sig, Fc, S, flags)
    assert torch.isfinite(out).all(), out
    gF, gS = torch.autograd.grad(out.sum(), (Fc, S))
    assert torch.isfinite(gF).all() and torch.isfinite(gS).all()


@pytest.mark.parametrize("centric", [False, True])
def test_float32_nll_survives_a_vanishing_model_error(centric):
    """At ``Fc / Sigma = 5e10``, whose fourth power float32 cannot hold, the float32 NLL
    is the float64 one to the few ulps of ``t`` the integrand is wide."""

    def nll(dtype):
        x = [torch.tensor([v], dtype=dtype) for v in (25.0, 1.0, 5.0, 1e-10)]
        return K.ml_intensity_nll_per_refl(*x, torch.tensor([centric])).item()

    assert nll(torch.float32) == pytest.approx(nll(torch.float64), abs=0.02)


# ---------------------------------------------------------------------------
# dispatch and dtype
# ---------------------------------------------------------------------------


def test_parity_gather_matches_elementwise_evaluation():
    """The gather/scatter split returns each reflection in its original slot, with
    or without precomputed indices, and takes ``|F_calc|`` of a complex model."""
    I, sig, Fc, S = _sweep(64, seed=7)
    flags = torch.arange(64) % 3 == 0
    want = torch.where(
        flags,
        K.centric_intensity_nll(I, sig, Fc, S),
        K.acentric_intensity_nll(I, sig, Fc, S),
    )
    got = K.ml_intensity_nll_per_refl(I, sig, Fc, S, flags)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-12)

    from torchref.base.targets.xray_ml_full import parity_indices

    phase = torch.polar(torch.ones_like(Fc), torch.linspace(0.0, 6.0, 64, dtype=DT))
    cached = K.ml_intensity_nll_per_refl(
        I, sig, Fc * phase, S, flags, idx=parity_indices(flags)
    )
    torch.testing.assert_close(cached, want, rtol=0, atol=1e-9)


def test_float64_defaults_to_the_exact_log_bessel():
    """The polynomial log-Bessel is good to ~5e-7, above the float64 quadrature
    error, so float64 input must take the exact one unless told otherwise."""
    I, sig, Fc, S = _sweep(100, seed=11)
    default = K.acentric_intensity_nll(I, sig, Fc, S)
    exact = K.acentric_intensity_nll(I, sig, Fc, S, li0e=K.log_i0e_exact)
    fast = K.acentric_intensity_nll(I, sig, Fc, S, li0e=K.log_i0e)
    assert torch.equal(default, exact)
    assert 0 < (fast - exact).abs().max().item() < 5e-6


def test_fast_log_bessel_accuracy_budget():
    x = torch.logspace(-6, 6, 4000, dtype=DT)
    err = (K.log_i0e(x) - K.log_i0e_exact(x)).abs().max().item()
    assert err < 5e-7, err


@pytest.mark.parametrize("centric", [False, True])
def test_float32_runs_and_tracks_float64(centric):
    """Single precision is the production dtype. Over the whole sweep, strong
    reflections with large ``F_calc**2 / Sigma`` included, it stays within float32
    rounding of the float64 value -- which is what the cancellation-free exponents
    are for."""
    I, sig, Fc, S = _sweep(2000, seed=13)
    flags = torch.full((2000,), centric, dtype=torch.bool)
    ref = K.ml_intensity_nll_per_refl(I, sig, Fc, S, flags)
    f32 = torch.float32
    got = K.ml_intensity_nll_per_refl(
        I.to(f32), sig.to(f32), Fc.to(f32), S.to(f32), flags
    )
    assert got.dtype == f32
    assert torch.isfinite(got).all()
    err = (got.to(DT) - ref).abs()
    assert (err <= 2e-4 + 2e-6 * ref.abs()).all(), (err / (1 + ref.abs())).max()


@pytest.mark.parametrize("n", [0, 1])
def test_degenerate_sizes(n):
    """Empty and single-reflection inputs, and a parity with no members."""
    I, sig, Fc, S = (v[:n] for v in _sweep(4))
    for flags in (torch.zeros(n, dtype=torch.bool), torch.ones(n, dtype=torch.bool)):
        out = K.ml_intensity_nll_per_refl(I, sig, Fc, S, flags)
        assert out.shape == (n,) and torch.isfinite(out).all()
