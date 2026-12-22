"""The moment-matched twinned intensity likelihood behind ``ml_i_twin``.

Pinned: :func:`twin_moment_match` returns domain 1 unchanged at ``a = 0`` and the mixed
intensity as ``Sigma -> 0``, for every parity pair, in float32 and float64; it is
differentiable; and its NLL against the exact two-domain likelihood, evaluated as an
outer integral over domain 1 with the validated ``ml_i`` integral over domain 2 inside,
is within the accuracy measured when the match was chosen (median |dNLL| under 0.06 per
reflection, 95th percentile under 0.3) and closer than the naive Rice about the root of
the mixed intensity, at ``a`` = 0.1, 0.3, 0.5. A reflection that is its own mate keeps
domain 1's density at any ``a``. The free-set estimator given both domains recovers the
per-domain ``alpha`` and model error that simulated twinned data were drawn with, where
the single-domain fit does not.
"""

import math

import pytest
import torch

from torchref.base.targets.xray_ml_intensity import (
    ml_intensity_nll_per_refl,
    twin_moment_match,
)
from torchref.refinement.model_error_estimation.sigma_a import (
    SigmaAEstimator,
    TwinMates,
)

pytestmark = pytest.mark.unit

PARITIES = [(False, False), (False, True), (True, False), (True, True)]


def _domain(n, centric, D, S, g):
    """Centre ``D |E|`` and an error-free intensity drawn about it."""
    if centric:
        A = D * torch.randn(n, generator=g, dtype=torch.float64).abs()
        return A, (A + torch.randn(n, generator=g, dtype=torch.float64) * S.sqrt()) ** 2
    E = torch.randn(n, 2, generator=g, dtype=torch.float64).norm(dim=1) / math.sqrt(2)
    A = D * E
    re = A + torch.randn(n, generator=g, dtype=torch.float64) * (S / 2).sqrt()
    im = torch.randn(n, generator=g, dtype=torch.float64) * (S / 2).sqrt()
    return A, re**2 + im**2


def _case(n, c1, c2, a, seed):
    g = torch.Generator().manual_seed(seed)
    D = 0.5 + 0.45 * torch.rand(n, generator=g, dtype=torch.float64)
    S = 1 - D**2
    A1, J1 = _domain(n, c1, D, S, g)
    A2, J2 = _domain(n, c2, D, S, g)
    J = (1 - a) * J1 + a * J2
    sig = (0.03 + 0.5 * torch.rand(n, generator=g, dtype=torch.float64)) * (1 + J)
    return A1, A2, S, J + sig * torch.randn(n, generator=g, dtype=torch.float64), sig


def _exact_nll(A1, A2, S, c1, c2, a, I, sig, n_t=1500):
    """Two-domain NLL: trapezoid over domain 1's amplitude, ``ml_i`` over domain 2.

    Given ``J1``, the Gaussian on ``I`` is a Gaussian on ``J2`` with mean
    ``(I - (1 - a) J1) / a`` and width ``sig / a`` -- exactly the integral ``ml_i``
    evaluates, which tests/unit/refinement/test_ml_intensity.py checks to 5e-8.
    """
    hi = A1 + 12 * S.sqrt() + 1.0
    t = torch.linspace(0, 1, n_t, dtype=torch.float64)[None, :] * hi[:, None]
    A, Sc = A1[:, None], S[:, None]
    if c1:
        logp = -0.5 * torch.log(2 * math.pi * Sc) + torch.logaddexp(
            -((t - A) ** 2) / (2 * Sc), -((t + A) ** 2) / (2 * Sc)
        )
    else:
        logp = (
            torch.log(2 * t / Sc).nan_to_num(neginf=-1e300)
            - (t - A) ** 2 / Sc
            + torch.log(torch.special.i0e(2 * t * A / Sc))
        )
    Ip = (I[:, None] - (1 - a) * t**2) / a
    flat = lambda v: v[:, None].expand_as(Ip).reshape(-1)  # noqa: E731
    inner = ml_intensity_nll_per_refl(
        Ip.reshape(-1),
        flat(sig / a),
        flat(A2),
        flat(S),
        torch.full((Ip.numel(),), c2),
    ).reshape(Ip.shape)
    w = torch.ones(n_t, dtype=torch.float64)
    w[0] = w[-1] = 0.5
    log_int = logp - inner - math.log(a) + torch.log(w)
    return -(torch.logsumexp(log_int, 1) + torch.log(hi / (n_t - 1)))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("c1, c2", PARITIES)
def test_exact_limits(c1, c2, dtype):
    g = torch.Generator().manual_seed(1)
    A1, A2 = (torch.rand(500, generator=g) * 50 + 1).to(dtype), torch.rand(500).to(
        dtype
    ) * 50
    S1, S2 = (torch.rand(500, generator=g) * 100 + 1).to(dtype), torch.rand(500).to(
        dtype
    ) * 100
    C1, C2 = torch.full((500,), c1), torch.full((500,), c2)
    NO = torch.zeros(500, dtype=torch.bool)
    A, S = twin_moment_match(A1, A2, S1, S2, C1, C2, 0.0, NO)
    torch.testing.assert_close(A, A1, rtol=1e-6, atol=0)
    torch.testing.assert_close(S, S1, rtol=1e-5, atol=0)
    tiny = torch.full_like(S1, 1e-8)
    A, S = twin_moment_match(A1, A2, tiny, tiny, C1, C2, 0.3, NO)
    torch.testing.assert_close(A**2, 0.7 * A1**2 + 0.3 * A2**2, rtol=1e-5, atol=0)
    assert bool((S < 1e-6).all())


def test_gradcheck():
    g = torch.Generator().manual_seed(2)
    args = [torch.rand(6, generator=g, dtype=torch.float64) * 5 + 0.5 for _ in range(4)]
    for t in args:
        t.requires_grad_(True)
    c1 = torch.tensor([False, True] * 3)
    c2 = torch.tensor([False, False, True, True, False, True])
    assert torch.autograd.gradcheck(
        lambda *x: twin_moment_match(*x, c1, c2, 0.3, c1 & ~c1), tuple(args)
    )


@pytest.mark.parametrize("a", [0.1, 0.3, 0.5])
@pytest.mark.parametrize("c1, c2", PARITIES)
def test_against_the_exact_likelihood(c1, c2, a):
    n = 150
    A1, A2, S, I, sig = _case(n, c1, c2, a, seed=int(100 * a) + 2 * c1 + c2)
    C1, C2 = torch.full((n,), c1), torch.full((n,), c2)
    exact = _exact_nll(A1, A2, S, c1, c2, a, I, sig)
    A, Sm = twin_moment_match(A1, A2, S, S, C1, C2, a, C1 & ~C1)
    err = (ml_intensity_nll_per_refl(I, sig, A, Sm, C1) - exact).abs()
    naive = ml_intensity_nll_per_refl(
        I, sig, ((1 - a) * A1**2 + a * A2**2).sqrt(), S, C1
    )
    assert float(err.median()) < 0.06, float(err.median())
    assert float(err.quantile(0.95)) < 0.3, float(err.quantile(0.95))
    assert float(err.median()) < float((naive - exact).abs().median())


def test_self_mapped_reflections_are_untwinned():
    """The two domains contribute one structure factor there, not two draws of it."""
    A = torch.linspace(0.1, 5.0, 40)
    S = torch.linspace(0.5, 2.0, 40)
    c = torch.arange(40) % 2 == 0
    own = torch.arange(40) % 4 < 2
    A_m, S_m = twin_moment_match(A, A, S, S, c, c, 0.4, own)
    assert torch.equal(A_m[own], A[own]) and torch.equal(S_m[own], S[own])
    assert bool((S_m[~own] < 0.9 * S[~own]).all())


def _twinned_free_set(a, D, noise, centric, n=20000):
    """Estimator arguments and :class:`TwinMates` for unit-power domains, 17 % of the
    reflections their own mate, amplitude noise ``noise``."""
    g = torch.Generator().manual_seed(3)
    S = torch.full((n,), 1 - D**2, dtype=torch.float64)
    A1, J1 = _domain(n, centric, D, S, g)
    A2, J2 = _domain(n, centric, D, S, g)
    own = torch.rand(n, generator=g) < 0.17
    A2, J2 = torch.where(own, A1, A2), torch.where(own, J1, J2)
    F1, F2 = A1 / D, A2 / D
    sig = torch.full((n,), noise, dtype=torch.float64)
    F_obs = ((1 - a) * J1 + a * J2).sqrt()
    F_obs = (F_obs + sig * torch.randn(n, generator=g, dtype=torch.float64)).abs()
    cen, one = torch.full((n,), centric), torch.ones(n)
    args = (
        F_obs.float(),
        ((1 - a) * F1**2 + a * F2**2).sqrt().float(),
        cen,
        one,
        torch.linspace(0.01, 0.25, n),
        torch.ones(n, dtype=torch.bool),
    )
    mates = TwinMates(F1.float(), F2.float(), cen, one, own, a)
    return args, {"sigma_obs": sig.float(), "sigma_a_max": 0.999}, mates


@pytest.mark.parametrize("centric", [False, True])
@pytest.mark.parametrize("noise", [0.03, 0.2])
@pytest.mark.parametrize("D", [0.8, 0.6])
@pytest.mark.parametrize("a", [0.2, 0.5])
def test_estimator_recovers_the_per_domain_error(a, D, noise, centric):
    args, kw, mates = _twinned_free_set(a, D, noise, centric)
    est = SigmaAEstimator().get(*args, **kw, twin=mates)
    S = 1 - D**2
    # The match is an approximation: weak centric models are its worst case (+0.08).
    assert float(est.alpha.mean()) == pytest.approx(D, abs=0.09)
    assert float(est.beta_model.mean()) == pytest.approx(S, rel=0.18)
    single = SigmaAEstimator().get(*args, **kw)
    assert float(single.beta_model.mean()) < 0.85 * S
