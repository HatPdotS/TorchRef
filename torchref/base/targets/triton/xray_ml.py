"""Triton (CUDA) kernel for the marginal X-ray likelihood (``ml_full`` and ``ml_i``).

``_marginal_xray_nll_kernel`` is specialised at compile time on ``OBS_POWER`` (1 = the
amplitude likelihood ``ml_full``, 2 = the intensity likelihood ``ml_i``) and ``CENTRIC``,
and returns the NLL and its analytical gradients wrt ``Fc`` and ``Sigma`` in one pass.
First-order only.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from .._dispatch import dense, first_order_only
from ..xray_ml_full import _gl_nodes

_LOG_2 = tl.constexpr(float(math.log(2.0)))
_LOG_2PI = tl.constexpr(float(math.log(2.0 * math.pi)))


@triton.jit
def _log1p_pos(u):
    s = 1.0 + u
    return tl.where(s == 1.0, u, tl.log(s) * (u / (s - 1.0)))


@triton.jit
def _tanh_pos(y):
    e2y = tl.exp(-2.0 * y)
    return (1.0 - e2y) / (1.0 + e2y)


@triton.jit
def _log_i0e_f(x):
    xc = tl.abs(x)
    t = tl.minimum(xc, 3.75) * (1.0 / 3.75)
    t2 = t * t
    p = 1.0 + t2 * (
        3.5156229
        + t2
        * (
            3.0899424
            + t2 * (1.2067492 + t2 * (0.2659732 + t2 * (0.0360768 + t2 * 0.0045813)))
        )
    )
    small = tl.log(p) - xc

    xl = tl.maximum(xc, 3.75)
    u = 3.75 / xl
    q = 0.39894228 + u * (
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
    large = tl.log(q) - 0.5 * tl.log(xl)
    return tl.where(xc <= 3.75, small, large)


@triton.jit
def _log_i0e_and_omr(x):
    xc = tl.abs(x)
    t = tl.minimum(xc, 3.75) * (1.0 / 3.75)
    t2 = t * t
    p = 1.0 + t2 * (
        3.5156229
        + t2
        * (
            3.0899424
            + t2 * (1.2067492 + t2 * (0.2659732 + t2 * (0.0360768 + t2 * 0.0045813)))
        )
    )
    dp = 3.5156229 + t2 * (
        6.1798848
        + t2
        * (3.6202476 + t2 * (1.0638928 + t2 * (0.1803840 + t2 * 0.0274878)))
    )
    small_val = tl.log(p) - xc
    small_omr = 1.0 - (2.0 * t * dp) / (3.75 * p)

    xl = tl.maximum(xc, 3.75)
    u = 3.75 / xl
    q = 0.39894228 + u * (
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
    dq = 0.01328592 + u * (
        0.00450638
        + u
        * (
            -0.00472695
            + u
            * (
                0.03665124
                + u
                * (
                    -0.10288530
                    + u * (0.15813222 + u * (-0.11533431 + u * 0.03139016))
                )
            )
        )
    )
    large_val = tl.log(q) - 0.5 * tl.log(xl)
    large_omr = (0.5 + (u * dq) / q) / xl

    is_small = xc <= 3.75
    return tl.where(is_small, small_val, large_val), tl.where(
        is_small, small_omr, large_omr
    )


@triton.jit
def _log_prior_t(t, Fc, inv_S, CENTRIC: tl.constexpr):
    d = t - Fc
    if CENTRIC:
        lp = -0.5 * d * d * inv_S + _log1p_pos(tl.exp(-2.0 * t * Fc * inv_S))
    else:
        lp = -d * d * inv_S + _log_i0e_f(2.0 * t * Fc * inv_S)
    return lp


@triton.jit
def _rho_j_t(t, J, obs, inv_sig, Fc, inv_S, CENTRIC: tl.constexpr):
    z = (obs - J) * inv_sig
    return _log_prior_t(t, Fc, inv_S, CENTRIC) - 0.5 * z * z


@triton.jit
def _drho_j_t(t, J, obs, inv_sig2, Fc, inv_S, CENTRIC: tl.constexpr):
    fc_s = Fc * inv_S
    meas = (obs - J) * inv_sig2
    if CENTRIC:
        y = t * fc_s
        yc = tl.maximum(y, 1e-3)
        ratio = tl.where(y < 1e-3, 1.0 - y * y * (1.0 / 3.0), _tanh_pos(yc) / yc)
        slope = -0.5 * inv_S + 0.5 * fc_s * fc_s * ratio + meas
    else:
        x = 2.0 * t * fc_s
        slope = -inv_S + 2.0 * fc_s * fc_s / (0.5 + tl.sqrt(x * x + 2.25)) + meas
    return slope


@triton.jit
def _curv_j_t(t, J, inv_sig2, Fc, inv_S, CENTRIC: tl.constexpr):
    fc_s = Fc * inv_S
    # a2 * a2 overflows for Fc / Sigma > 4e9, so each a2 is divided first.
    a2 = fc_s * fc_s
    if CENTRIC:
        y = t * fc_s
        yc = tl.maximum(y, 0.05)
        th = _tanh_pos(yc)
        model = tl.where(
            y < 0.05,
            a2 * a2 * ((2.0 / 3.0) - (8.0 / 15.0) * y * y),
            (a2 / yc) * (a2 / (yc * yc)) * (th - yc * (1.0 - th * th)),
        )
        curv = inv_sig2 + 0.25 * model
    else:
        q = tl.sqrt(4.0 * J * a2 + 2.25)
        p = 0.5 + q
        curv = inv_sig2 + 4.0 * (a2 / q) * (a2 / (p * p))
    return curv


@triton.jit
def _log_h_p1(t, obs, inv_2s2, Fc, inv_S, CENTRIC: tl.constexpr):
    tc = tl.maximum(t, 1e-30)
    df = obs - tc
    lp = _log_prior_t(tc, Fc, inv_S, CENTRIC) - df * df * inv_2s2
    if CENTRIC:
        log_h = lp
    else:
        log_h = lp + tl.log(tc)
    return log_h


@triton.jit
def _marginal_xray_nll_kernel(
    out_nll_ptr,
    out_dFc_ptr,
    out_dSigma_ptr,
    obs_ptr,
    sigma_ptr,
    Fc_ptr,
    Sigma_ptr,
    gl_x_ptr,
    gl_w_ptr,
    n_sigma,
    N,
    OBS_POWER: tl.constexpr,
    CENTRIC: tl.constexpr,
    N_QUAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    valid = offs < N

    obs = tl.load(obs_ptr + offs, mask=valid, other=0.0)
    sigma = tl.load(sigma_ptr + offs, mask=valid, other=1.0)
    Fc = tl.load(Fc_ptr + offs, mask=valid, other=0.0)
    Sigma = tl.load(Sigma_ptr + offs, mask=valid, other=1.0)

    inv_S = 1.0 / Sigma
    inv_sig = 1.0 / sigma
    inv_sig2 = inv_sig * inv_sig

    if OBS_POWER == 1:
        inv_2s2 = 0.5 * inv_sig2
        if CENTRIC:
            prior_a = 0.5 * inv_S
            prior_b = Fc * inv_S
        else:
            prior_a = inv_S
            prior_b = 2.0 * Fc * inv_S
        a = prior_a + inv_2s2
        t0 = (obs * inv_sig2 + prior_b) / (2.0 * a)
        s = 1.0 / tl.sqrt(2.0 * a)
        lo = tl.maximum(t0 - n_sigma * s, 0.0)
        hi = t0 + n_sigma * s
        half_w = 0.5 * (hi - lo)
        mid = 0.5 * (hi + lo)
        shift = tl.maximum(
            _log_h_p1(t0, obs, inv_2s2, Fc, inv_S, CENTRIC),
            tl.maximum(
                _log_h_p1(obs, obs, inv_2s2, Fc, inv_S, CENTRIC),
                _log_h_p1(Fc, obs, inv_2s2, Fc, inv_S, CENTRIC),
            ),
        )
    else:
        lo = tl.zeros([BLOCK], dtype=tl.float32)
        hi = tl.sqrt(tl.maximum(tl.maximum(Fc * Fc, obs), 0.0))
        for _ in range(24):
            m = 0.5 * (lo + hi)
            rising = _drho_j_t(m, m * m, obs, inv_sig2, Fc, inv_S, CENTRIC) > 0.0
            lo = tl.where(rising, m, lo)
            hi = tl.where(rising, hi, m)

        t0 = 0.5 * (lo + hi)
        J0 = t0 * t0
        peak = _rho_j_t(t0, J0, obs, inv_sig, Fc, inv_S, CENTRIC)
        width = n_sigma / tl.sqrt(_curv_j_t(t0, J0, inv_sig2, Fc, inv_S, CENTRIC))
        level = peak - 0.5 * n_sigma * n_sigma
        reach = n_sigma * sigma

        J_hi = J0 + width
        for _ in range(6):
            t_h = tl.sqrt(J_hi)
            gap = _rho_j_t(t_h, J_hi, obs, inv_sig, Fc, inv_S, CENTRIC) - level
            slope = tl.minimum(
                _drho_j_t(t_h, J_hi, obs, inv_sig2, Fc, inv_S, CENTRIC), -1e-30
            )
            J_hi = tl.minimum(tl.maximum(J_hi - gap / slope, J0), J0 + reach)

        J_min = tl.maximum(J0 - reach, 0.0)
        J_lo = tl.maximum(J0 - width, 0.0)
        for _ in range(6):
            t_l = tl.sqrt(J_lo)
            gap = _rho_j_t(t_l, J_lo, obs, inv_sig, Fc, inv_S, CENTRIC) - level
            slope = tl.maximum(
                _drho_j_t(t_l, J_lo, obs, inv_sig2, Fc, inv_S, CENTRIC), 1e-30
            )
            J_lo = tl.minimum(tl.maximum(J_lo - gap / slope, J_min), J0)

        t_lo = tl.sqrt(J_lo)
        t_hi = tl.sqrt(J_hi)
        half_w = 0.5 * (t_hi - t_lo)
        mid = 0.5 * (t_hi + t_lo)
        if CENTRIC:
            shift = peak
        else:
            shift = peak + tl.log(tl.maximum(t_hi, 1e-30))

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    acc_dFc = tl.zeros([BLOCK], dtype=tl.float32)
    acc_dS = tl.zeros([BLOCK], dtype=tl.float32)
    two_inv_S = 2.0 * inv_S
    inv_S2 = inv_S * inv_S

    for k in range(N_QUAD):
        xk = tl.load(gl_x_ptr + k)
        wk = tl.load(gl_w_ptr + k)
        t = tl.maximum(mid + half_w * xk, 1e-30)
        d = t - Fc
        if OBS_POWER == 1:
            pred = t
        else:
            pred = t * t
        z = (obs - pred) * inv_sig
        log_meas = -0.5 * z * z

        if CENTRIC:
            e2y = tl.exp(-2.0 * t * Fc * inv_S)
            log_h = -0.5 * d * d * inv_S + _log1p_pos(e2y) + log_meas
            wt = wk * tl.exp(log_h - shift)
            p = e2y / (1.0 + e2y)
            acc += wt
            acc_dFc += wt * ((d - 2.0 * t * p) * inv_S)
            acc_dS += wt * ((0.5 * d * d + 2.0 * t * Fc * p) * inv_S2)
        else:
            li0e, omr = _log_i0e_and_omr(t * Fc * two_inv_S)
            log_h = -d * d * inv_S + li0e + log_meas + tl.log(t)
            wt = wk * tl.exp(log_h - shift)
            acc += wt
            acc_dFc += wt * (two_inv_S * (d - t * omr))
            acc_dS += wt * ((d * d + 2.0 * t * Fc * omr) * inv_S2)

    if CENTRIC:
        c = -0.5 * (_LOG_2PI + tl.log(Sigma)) - 0.5 * _LOG_2PI - tl.log(sigma)
        dS_const = 0.5 * inv_S
    else:
        c = _LOG_2 - tl.log(Sigma) - 0.5 * _LOG_2PI - tl.log(sigma)
        dS_const = inv_S

    nll = -(tl.log(acc) + tl.log(half_w) + shift + c)
    inv_acc = 1.0 / acc
    tl.store(out_nll_ptr + offs, nll, mask=valid)
    tl.store(out_dFc_ptr + offs, -acc_dFc * inv_acc, mask=valid)
    tl.store(out_dSigma_ptr + offs, -acc_dS * inv_acc + dS_const, mask=valid)


class _MarginalXrayTriton(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        obs,
        sigma,
        Fc,
        Sigma,
        obs_power: int,
        centric: bool,
        n_quad: int,
        n_sigma: float,
    ):
        assert obs.is_cuda and obs.dtype == torch.float32
        obs, sigma, Fc, Sigma = dense(obs, sigma, Fc, Sigma)
        n = obs.numel()
        out_nll = torch.empty_like(obs)
        out_dFc = torch.empty_like(obs)
        out_dSigma = torch.empty_like(obs)
        if n > 0:
            gl_x, gl_w = _gl_nodes(n_quad, obs.dtype, obs.device)
            gl_x, gl_w = dense(gl_x, gl_w)
            BLOCK = 256
            grid = (triton.cdiv(n, BLOCK),)
            _marginal_xray_nll_kernel[grid](
                out_nll,
                out_dFc,
                out_dSigma,
                obs,
                sigma,
                Fc,
                Sigma,
                gl_x,
                gl_w,
                float(n_sigma),
                n,
                OBS_POWER=int(obs_power),
                CENTRIC=bool(centric),
                N_QUAD=int(n_quad),
                BLOCK=BLOCK,
            )
        ctx.save_for_backward(out_dFc, out_dSigma)
        return out_nll

    @staticmethod
    @first_order_only
    def backward(ctx, grad_out):
        dFc, dSigma = ctx.saved_tensors
        g_Fc = grad_out * dFc if ctx.needs_input_grad[2] else None
        g_Sigma = grad_out * dSigma if ctx.needs_input_grad[3] else None
        return None, None, g_Fc, g_Sigma, None, None, None, None


def marginal_xray_nll_triton(
    obs: torch.Tensor,
    sigma: torch.Tensor,
    Fc: torch.Tensor,
    Sigma: torch.Tensor,
    obs_power: int,
    centric: bool,
    n_quad: int,
    n_sigma: float,
) -> torch.Tensor:
    """CUDA row of :data:`torchref.base.targets._marginal.MARGINAL_BACKENDS`.

    Arguments as :func:`torchref.base.targets._marginal.marginal_nll`; the four tensors must
    be float32 and share one shape. First-order only.
    """
    return _MarginalXrayTriton.apply(
        obs, sigma, Fc, Sigma, int(obs_power), bool(centric), int(n_quad), float(n_sigma)
    )
