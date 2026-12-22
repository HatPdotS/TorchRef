"""Intensity maximum-likelihood (MLI) X-ray math: model error and intensity error.

The intensity counterpart of :mod:`torchref.base.targets.xray_ml_full`. The model
error (``Sigma = epsilon * beta_model``) is the same Rice / folded-normal density of
the error-free amplitude ``t`` about ``F_calc``; the measurement error is a Gaussian
on the measured **intensity**, so the unknown ``t`` is marginalised against
``t**2`` rather than ``t`` (MLI of Pannu & Read, 1996)::

    p(I_obs | F_calc) = int_0^inf dt  p_m(t)  *  N(I_obs; t**2, sigma_I)

Nothing here needs ``I_obs >= 0``: a negative measured intensity is an ordinary
observation of a small true one, which is the reason to fit intensities instead of
French-Wilson amplitudes.

Neither parity has a closed form (the exponent is quartic in ``t``), so both go
through 1-D Gauss-Legendre quadrature in ``t``. The window is found in
``J = t**2``, where the log-integrand is concave for both parities; see
:func:`_window`.

Every exponent is written in its cancellation-free form -- ``-(t - F_calc)**2 / Sigma``
plus a scaled Bessel or ``log1p`` term, never ``-t**2/Sigma + log I0(.) - F_calc**2/Sigma``
-- because for a strong reflection the three terms are each ``F_calc**2 / Sigma`` and
their float32 sum would lose the O(1) result.
"""

import math

import torch

from ._marginal import marginal_nll
from .xray_ml_full import N_QUAD, N_SIGMA, _gl_nodes, parity_indices

__all__ = [
    "acentric_intensity_nll",
    "centric_intensity_nll",
    "ml_intensity_nll_per_refl",
    "twin_moment_match",
]

LOG_2PI = math.log(2.0 * math.pi)

_VAR_FLOOR = 1e-10
# sigma_I is floored at this fraction of the reflection's intensity scale. Below it
# the integrand in t is narrower than float32 can place nodes (width / t =
# sigma_I / 2 I), and no measurement is that precise: it caps I / sigma_I at 1e4.
_SIGMA_REL_FLOOR = 1e-4
# Bisection steps for the mode and Newton steps for each window edge. 32 halvings
# place the mode to 2e-10 of its bracket; 6 Newton steps from the Laplace estimate
# bring the quadrature error at N_QUAD nodes below 1e-7 over the regimes swept in
# tests/unit/refinement/test_ml_intensity.py, and fewer leave a too-wide window.
_MODE_ITERS = 32
_EDGE_ITERS = 6


# =====================================================================
# scaled log-Bessel: log(I0(x) * exp(-x))
# =====================================================================


def log_i0e_exact(x: torch.Tensor) -> torch.Tensor:
    """``log(I0(x) exp(-|x|))`` from ATen's exp-scaled Bessel; the float64 reference."""
    return torch.log(torch.special.i0e(x))


def log_i0e(x: torch.Tensor) -> torch.Tensor:
    """Branchless ``log(I0(x) exp(-|x|))`` (Abramowitz & Stegun 9.8.1 / 9.8.2).

    The scaled form of :func:`torchref.base.targets.xray_ml_full.log_i0`, with the
    same polynomials and the same accuracy (about 5e-7 absolute), but without the
    leading ``+x`` of the large-argument branch: the caller pairs it with
    ``-(t - F_calc)**2 / Sigma``, which already holds that term.
    """
    xc = torch.abs(x)

    t = torch.clamp(xc, max=3.75) / 3.75
    t2 = t * t
    small = (
        torch.log(
            1.0
            + t2
            * (
                3.5156229
                + t2
                * (
                    3.0899424
                    + t2
                    * (1.2067492 + t2 * (0.2659732 + t2 * (0.0360768 + t2 * 0.0045813)))
                )
            )
        )
        - xc
    )

    xl = torch.clamp(xc, min=3.75)
    u = 3.75 / xl
    poly = 0.39894228 + u * (
        0.01328592
        + u
        * (
            0.00225319
            + u
            * (
                -0.00157565
                + u
                * (
                    0.00916281
                    + u
                    * (
                        -0.02057706
                        + u * (0.02635537 + u * (-0.01647633 + u * 0.00392377))
                    )
                )
            )
        )
    )
    large = torch.log(poly) - 0.5 * torch.log(xl)

    return torch.where(xc <= 3.75, small, large)


# =====================================================================
# the log-integrand, as a function of J = t**2
# =====================================================================


def _rho(J, I_obs, sigma, Fc, inv_S, centric: bool, li0e):
    """Log-integrand in ``J`` without its Jacobian and without constants.

    Concave in ``J`` for both parities: the measurement term is a parabola, and
    ``log I0(c sqrt(J))`` and ``log cosh(c sqrt(J))`` are concave because their
    power series in ``J`` have log-concave coefficients. The acentric integrand in
    ``t`` is ``t * exp(rho)``; the centric one is ``exp(rho)``.
    """
    t = torch.sqrt(J)
    z = (I_obs - J) / sigma
    d = t - Fc
    if centric:
        prior = -0.5 * d * d * inv_S + torch.log1p(torch.exp(-2.0 * t * Fc * inv_S))
    else:
        prior = -d * d * inv_S + li0e(2.0 * t * Fc * inv_S)
    return prior - 0.5 * z * z


def _drho(J, I_obs, sigma, Fc, inv_S, centric: bool):
    """``d rho / dJ``, finite at ``J = 0``. Used only to place the window, so the
    acentric Bessel ratio is the Amos bound ``x / (1/2 + sqrt(x**2 + 9/4))``, which
    is exact in both limits and within 4 % between.
    """
    t = torch.sqrt(J)
    meas = (I_obs - J) / (sigma * sigma)
    if centric:
        y = t * Fc * inv_S
        ratio = torch.where(
            y < 1e-3, 1.0 - y * y / 3.0, torch.tanh(y) / torch.clamp(y, min=1e-3)
        )
        return -0.5 * inv_S + 0.5 * (Fc * inv_S) ** 2 * ratio + meas
    x = 2.0 * t * Fc * inv_S
    return -inv_S + 2.0 * (Fc * inv_S) ** 2 / (0.5 + torch.sqrt(x * x + 2.25)) + meas


def _curvature(J, sigma, Fc, inv_S, centric: bool):
    """``-d2 rho / dJ2``, from the same approximations as :func:`_drho`. At least
    ``1 / sigma**2``: the model term is concave too.

    The model term is ``(Fc / Sigma)**4`` over a cube of about ``t Fc / Sigma``. The
    fourth power alone overflows float32 for ``Fc / Sigma > 4e9``, so each square is
    divided before the two are multiplied.
    """
    a2 = (Fc * inv_S) ** 2
    if centric:
        y = torch.sqrt(J) * Fc * inv_S
        yc = torch.clamp(y, min=0.05)
        th = torch.tanh(yc)
        model = 0.25 * torch.where(
            y < 0.05,
            a2 * a2 * (2.0 / 3.0 - (8.0 / 15.0) * y * y),
            (a2 / yc) * (a2 / (yc * yc)) * (th - yc * (1.0 - th * th)),
        )
    else:
        q = torch.sqrt(4.0 * J * a2 + 2.25)
        model = 4.0 * (a2 / q) * (a2 / (0.5 + q) ** 2)
    return 1.0 / (sigma * sigma) + model


def _window(
    I_obs, sigma, Fc, inv_S, centric: bool, n_sigma: float, li0e
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Integration window ``[t_lo, t_hi]`` and the peak value of ``rho``.

    The window is the level set ``rho >= max(rho) - n_sigma**2 / 2``, found in
    ``J`` where ``rho`` is concave. A Laplace width at the mode is not enough here:
    when the model and the measurement pull ``rho''`` to zero at the mode (a weak
    centric reflection with ``I_obs ~ sigma_I**2 / 2 Sigma``) the peak is a flat-topped
    quartic and the Laplace window is unbounded.

    The mode is bisected on the sign of ``rho'`` (it lies below ``max(F_calc**2,
    I_obs)``, where both factors already fall). Each edge starts at the Laplace
    estimate from the curvature at the mode and is refined by Newton steps on
    ``rho - level``. On a concave function a Newton step from inside the level set
    lands outside it and every later step approaches the root from outside, so an
    unconverged edge widens the window; it never cuts mass. Both edges stay within
    ``J0 +- n_sigma * sigma``, a bound that holds because ``rho'' <= -1 / sigma**2``.
    """
    zero = torch.zeros_like(I_obs)
    lo = zero
    hi = torch.sqrt(torch.maximum(torch.maximum(Fc * Fc, I_obs), zero))
    for _ in range(_MODE_ITERS):
        mid = 0.5 * (lo + hi)
        rising = _drho(mid * mid, I_obs, sigma, Fc, inv_S, centric) > 0
        lo = torch.where(rising, mid, lo)
        hi = torch.where(rising, hi, mid)
    t0 = 0.5 * (lo + hi)
    J0 = t0 * t0
    peak = _rho(J0, I_obs, sigma, Fc, inv_S, centric, li0e)
    level = peak - 0.5 * n_sigma * n_sigma
    reach = n_sigma * sigma
    width = n_sigma / torch.sqrt(_curvature(J0, sigma, Fc, inv_S, centric))

    J_hi = J0 + width
    for _ in range(_EDGE_ITERS):
        gap = _rho(J_hi, I_obs, sigma, Fc, inv_S, centric, li0e) - level
        slope = _drho(J_hi, I_obs, sigma, Fc, inv_S, centric)
        J_hi = J_hi - gap / torch.clamp(slope, max=-1e-30)
        J_hi = torch.minimum(torch.maximum(J_hi, J0), J0 + reach)

    # Where the level set reaches J = 0 the clamp holds the edge there: the support
    # boundary is the edge.
    J_min = torch.clamp(J0 - reach, min=0.0)
    J_lo = torch.clamp(J0 - width, min=0.0)
    for _ in range(_EDGE_ITERS):
        gap = _rho(J_lo, I_obs, sigma, Fc, inv_S, centric, li0e) - level
        slope = _drho(J_lo, I_obs, sigma, Fc, inv_S, centric)
        J_lo = J_lo - gap / torch.clamp(slope, min=1e-30)
        J_lo = torch.minimum(torch.maximum(J_lo, J_min), J0)

    return torch.sqrt(J_lo), torch.sqrt(J_hi), peak


# =====================================================================
# quadrature
# =====================================================================


def _intensity_nll(I_obs, sigma, Fc, Sigma, centric: bool, n_quad, n_sigma, li0e):
    """Per-reflection NLL of one parity, on the fused kernel of the device if it has one.

    An explicit ``li0e`` selects the portable form, the only one that takes it.
    """
    n_quad = N_QUAD if n_quad is None else n_quad
    n_sigma = N_SIGMA if n_sigma is None else n_sigma
    if li0e is not None:
        return _intensity_nll_portable(
            I_obs, sigma, Fc, Sigma, centric, n_quad, n_sigma, li0e
        )
    return marginal_nll(
        I_obs,
        sigma,
        Fc,
        Sigma,
        obs_power=2,
        centric=centric,
        n_quad=n_quad,
        n_sigma=n_sigma,
    )


def _intensity_nll_portable(
    I_obs, sigma, Fc, Sigma, centric: bool, n_quad, n_sigma, li0e=None
):
    """Gauss-Legendre in ``t`` + log-sum-exp in torch ops, on any device and dtype.

    The window and the shift are **detached**: they only have to cover the mass and
    keep ``exp`` in range, and differentiating the negligible truncation error would
    only complicate the graph. ``t = 0`` is an interval endpoint, so the support
    boundary of the amplitude is exact.
    """
    if li0e is None:
        # dtype-ok: selects the reference log-Bessel for float64, not an allocation
        li0e = log_i0e_exact if I_obs.dtype is torch.float64 else log_i0e
    inv_S = 1.0 / Sigma

    with torch.no_grad():
        t_lo, t_hi, peak = _window(I_obs, sigma, Fc, inv_S, centric, n_sigma, li0e)
        half = 0.5 * (t_hi - t_lo)
        mid = 0.5 * (t_hi + t_lo)
        # The acentric integrand carries the Jacobian t <= t_hi on top of rho, so
        # this bounds the log-integrand from above; exp() below cannot overflow.
        shift = peak if centric else peak + torch.log(torch.clamp(t_hi, min=1e-30))

    x, w = _gl_nodes(n_quad, I_obs.dtype, I_obs.device)
    acc = torch.zeros_like(I_obs)
    for k in range(n_quad):
        t = mid + half * x[k]
        log_h = _rho(t * t, I_obs, sigma, Fc, inv_S, centric, li0e)
        if not centric:
            log_h = log_h + torch.log(torch.clamp(t, min=1e-30))
        acc = acc + w[k] * torch.exp(log_h - shift)

    log_sigma = torch.log(sigma)
    if centric:
        # p_m(t) = N(t; Fc, Sigma) * (1 + exp(-2 t Fc / Sigma)); the bracket is in rho.
        const = -0.5 * (LOG_2PI + torch.log(Sigma)) - 0.5 * LOG_2PI - log_sigma
    else:
        const = math.log(2.0) - torch.log(Sigma) - 0.5 * LOG_2PI - log_sigma
    return -(torch.log(acc) + torch.log(half) + shift + const)


def acentric_intensity_nll(
    I_obs: torch.Tensor,
    sigma_I: torch.Tensor,
    Fc: torch.Tensor,
    Sigma: torch.Tensor,
    n_quad: int | None = None,
    n_sigma: float | None = None,
    li0e=None,
) -> torch.Tensor:
    """Per-reflection acentric intensity NLL, Rice (x) Gaussian-on-intensity.

    Parameters
    ----------
    I_obs : torch.Tensor
        Observed intensities, shape (N,); may be negative.
    sigma_I : torch.Tensor
        Their standard uncertainties, shape (N,), positive, same units.
    Fc : torch.Tensor
        Non-negative mean amplitude the Rice density centres on, shape (N,), on the
        scale of ``sqrt(I_obs)``. Differentiable.
    Sigma : torch.Tensor
        Complex model-error variance ``epsilon * beta_model``, shape (N,), positive,
        on the scale of ``I_obs``. Differentiable.
    n_quad : int, optional
        Gauss-Legendre nodes. Default
        :data:`torchref.base.targets.xray_ml_full.N_QUAD`.
    n_sigma : float, optional
        Window half-width in standard deviations of a Gaussian of equal drop.
        Default :data:`torchref.base.targets.xray_ml_full.N_SIGMA`.
    li0e : callable, optional
        ``log(I0(x) exp(-x))``. Default :func:`log_i0e_exact` for float64 inputs and
        the fast :func:`log_i0e` otherwise.

    Returns
    -------
    torch.Tensor
        ``-log p(I_obs | Fc)``, shape (N,).
    """
    return _intensity_nll(I_obs, sigma_I, Fc, Sigma, False, n_quad, n_sigma, li0e)


def centric_intensity_nll(
    I_obs: torch.Tensor,
    sigma_I: torch.Tensor,
    Fc: torch.Tensor,
    Sigma: torch.Tensor,
    n_quad: int | None = None,
    n_sigma: float | None = None,
) -> torch.Tensor:
    """Per-reflection centric intensity NLL, folded normal (x) Gaussian-on-intensity.

    Parameters and return value as :func:`acentric_intensity_nll`; ``Sigma`` is the
    real variance of the folded normal, as in
    :func:`torchref.base.targets.xray_ml_full.centric_nll`. Unlike that amplitude
    form this one has no closed form and is integrated numerically.
    """
    return _intensity_nll(I_obs, sigma_I, Fc, Sigma, True, n_quad, n_sigma, None)


# =====================================================================
# per-reflection dispatch
# =====================================================================


def ml_intensity_nll_per_refl(
    I_obs: torch.Tensor,
    sigma_I: torch.Tensor,
    F_calc: torch.Tensor,
    Sigma: torch.Tensor,
    centric_flags: torch.Tensor,
    idx: tuple[torch.Tensor, torch.Tensor] | None = None,
    n_quad: int | None = None,
    n_sigma: float | None = None,
    li0e=None,
) -> torch.Tensor:
    """Per-reflection intensity ML NLL over both parities (not masked or summed).

    Parameters
    ----------
    I_obs : torch.Tensor
        Observed intensities, shape (N,); negative values are valid observations.
    sigma_I : torch.Tensor
        Standard uncertainties of ``I_obs``, shape (N,). Floored at ``1e-4`` of each
        reflection's intensity scale ``|I_obs| + Sigma``; never multiplied by
        ``epsilon``, being an error of the measurement and not of the model.
    F_calc : torch.Tensor
        Model amplitudes of shape (N,), real or complex, already scaled and already
        multiplied by ``alpha`` if the likelihood is centred on ``alpha * |F_calc|``.
    Sigma : torch.Tensor
        ``epsilon * beta_model`` of shape (N,): the model error **alone**. A variance
        that already contains the measurement error would count it twice.
    centric_flags : torch.Tensor
        Bool, shape (N,), True for centric reflections.
    idx : tuple of torch.Tensor, optional
        ``(idx_acentric, idx_centric)`` from
        :func:`torchref.base.targets.xray_ml_full.parity_indices`; passing it avoids a
        ``nonzero`` and its device sync on every call.
    n_quad, n_sigma, li0e : optional
        As in :func:`acentric_intensity_nll`.

    Returns
    -------
    torch.Tensor
        Shape (N,), in ``I_obs``'s dtype. The two parities are gathered, evaluated
        and scattered back, so neither quadrature runs on the other's reflections.
    """
    I_obs = I_obs.reshape(-1)
    Fc = torch.abs(F_calc).reshape(-1).to(I_obs.dtype)
    Sigma = torch.clamp(Sigma.reshape(-1).to(I_obs.dtype), min=_VAR_FLOOR)
    floor = _SIGMA_REL_FLOOR * (torch.abs(I_obs) + Sigma.detach())
    sig = torch.maximum(sigma_I.reshape(-1).to(I_obs.dtype), floor)

    if idx is None:
        idx = parity_indices(centric_flags)
    ia, ic = idx

    out = torch.zeros_like(I_obs)
    for sel, centric in ((ia, False), (ic, True)):
        if sel.numel():
            out = out.scatter(
                0,
                sel,
                _intensity_nll(
                    I_obs.index_select(0, sel),
                    sig.index_select(0, sel),
                    Fc.index_select(0, sel),
                    Sigma.index_select(0, sel),
                    centric,
                    n_quad,
                    n_sigma,
                    li0e,
                ),
            )
    return out


def twin_moment_match(
    A1: torch.Tensor,
    A2: torch.Tensor,
    S1: torch.Tensor,
    S2: torch.Tensor,
    centric1: torch.Tensor,
    centric2: torch.Tensor,
    twin_fraction: float,
    self_mapped: torch.Tensor,
):
    """One Rice ``(A', Sigma')`` with the moments of a two-domain twin's true intensity.

    The twinned error-free intensity is ``J = (1 - a) J1 + a J2``, the domains
    independent given the model, ``J_i = t_i**2`` with ``t_i`` Rice about ``A_i`` at
    variance ``S_i``. Its mean ``m`` and variance ``v`` are matched to a single Rice of
    the reflection's own parity (that of domain 1): mean ``A'**2 + S'``, variance
    ``k (S'**2 + 2 A'**2 S')`` with ``k = 2`` centric, 1 acentric. Exact at ``a = 0`` and
    as ``S_i -> 0``; checked against the 2-D integral in
    ``tests/unit/refinement/test_ml_intensity_twin.py``.

    Parameters
    ----------
    A1, A2 : torch.Tensor
        ``(N,)`` centres of the two domains, ``alpha |F_calc|`` at ``h`` and at ``T h``.
    S1, S2 : torch.Tensor
        ``(N,)`` complex variances ``epsilon * beta_model`` at ``h`` and at ``T h``.
    centric1, centric2 : torch.Tensor
        ``(N,)`` bool parities of ``h`` and ``T h``; they differ when the twin law maps a
        centric zone onto an acentric one.
    twin_fraction : float
        ``a`` in ``[0, 0.5]``.
    self_mapped : torch.Tensor
        Bool, ``T h`` is symmetry-equivalent to ``h``. There ``J1`` and ``J2`` are one
        number rather than independent draws, ``J = J1`` whatever ``a`` is, and
        ``(A1, S1)`` is returned.

    Returns
    -------
    A, S : torch.Tensor
        ``(N,)`` centre and variance to pass to
        :func:`ml_intensity_nll_per_refl` with ``centric1``.
    """
    a = float(twin_fraction)
    I1, I2 = A1 * A1, A2 * A2
    m1, m2 = I1 + S1, I2 + S2
    v1 = torch.where(centric1, 2.0, 1.0) * S1 * (S1 + 2.0 * I1)
    v2 = torch.where(centric2, 2.0, 1.0) * S2 * (S2 + 2.0 * I2)
    k = torch.where(centric1, 2.0, 1.0).to(A1.dtype)
    m = (1.0 - a) * m1 + a * m2
    v = (1.0 - a) ** 2 * v1 + a**2 * v2
    # m**2 - v/k expanded so that no term cancels: domain 1 shares the target parity and
    # contributes exactly I1**2; the mate contributes m2**2 - v2/k, which is I2**2 for a
    # matching parity and the closed forms below otherwise. The direct difference loses
    # I**2 against S**2 in float32 for every weak reflection.
    t2 = torch.where(
        centric1 == centric2,
        I2 * I2,
        torch.where(
            centric1,
            I2 * I2 + I2 * S2 + 0.5 * S2 * S2,
            I2 * I2 - 2.0 * I2 * S2 - S2 * S2,
        ),
    )
    D = (1.0 - a) ** 2 * I1 * I1 + a**2 * t2 + 2.0 * a * (1.0 - a) * m1 * m2
    # The floor keeps A' = D**0.25 differentiable; below it the match is the Wilson
    # limit (A' -> 0, S' -> m), reached only for reflections ~1e-6 of their own mean.
    root = torch.sqrt(torch.clamp(D, min=(1e-6 * m.detach()) ** 2))
    return (
        torch.where(self_mapped, A1, torch.sqrt(root)),
        torch.where(self_mapped, S1, v / (k * (m + root))),
    )
