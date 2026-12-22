"""Metal kernel for the marginal X-ray likelihood (``ml_full`` and ``ml_i``).

One templated primitive ``eval_marginal<OBS_POWER, CENTRIC>`` computes::

    L = -log int_{t_lo}^{t_hi} p_prior(t; Fc, Sigma, CENTRIC) * N(obs; t**OBS_POWER, sigma) dt

and its analytical gradients wrt ``Fc`` and ``Sigma`` in one pass, one GPU thread per
reflection. ``OBS_POWER = 1`` is the amplitude likelihood ``ml_full``, ``OBS_POWER = 2`` the
intensity likelihood ``ml_i``. First-order only.
"""

from __future__ import annotations

import traceback
from typing import Optional, Tuple

import torch

from torchref.base.targets._dispatch import dense, first_order_only
from torchref.base.targets.xray_ml_full import _gl_nodes

MSL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

constant float LOG_2   = 0.6931471805599453f;
constant float LOG_2PI = 1.8378770664093453f;
constant int   MODE_ITERS = 24;   // full float32 mantissa precision
constant int   EDGE_ITERS = 6;

// Accurate log(1 + u) for u >= 0 (Metal has no built-in log1p).
inline float log1p_pos(float u) {
    float s = 1.0f + u;
    return (s == 1.0f) ? u : log(s) * (u / (s - 1.0f));
}

// log(I0(x) * exp(-|x|)) (Abramowitz & Stegun 9.8.1 / 9.8.2).
inline float log_i0e_f(float x) {
    float xc = fabs(x);
    if (xc <= 3.75f) {
        float t = xc * (1.0f / 3.75f);
        float t2 = t * t;
        float p = 1.0f + t2 * (3.5156229f + t2 * (3.0899424f + t2 * (
                  1.2067492f + t2 * (0.2659732f + t2 * (0.0360768f + t2 * 0.0045813f)))));
        return log(p) - xc;
    } else {
        float u = 3.75f / xc;
        float q = 0.39894228f + u * (0.01328592f + u * (0.00225319f + u * (
                 -0.00157565f + u * (0.00916281f + u * (-0.02057706f + u * (
                  0.02635537f + u * (-0.01647633f + u * 0.00392377f)))))));
        return log(q) - 0.5f * log(xc);
    }
}

// float2(log_i0e(x), 1 - d/dx log(I0(x))) for x >= 0, cancellation-free for large x.
inline float2 log_i0e_and_omr(float x) {
    float xc = fabs(x);
    if (xc <= 3.75f) {
        float t = xc * (1.0f / 3.75f);
        float t2 = t * t;
        float p = 1.0f + t2 * (3.5156229f + t2 * (3.0899424f + t2 * (
                  1.2067492f + t2 * (0.2659732f + t2 * (0.0360768f + t2 * 0.0045813f)))));
        float dp = 3.5156229f + t2 * (6.1798848f + t2 * (3.6202476f + t2 * (
                   1.0638928f + t2 * (0.1803840f + t2 * 0.0274878f))));
        float r = (2.0f * t * dp) / (3.75f * p);
        return float2(log(p) - xc, 1.0f - r);
    } else {
        float u = 3.75f / xc;
        float q = 0.39894228f + u * (0.01328592f + u * (0.00225319f + u * (
                 -0.00157565f + u * (0.00916281f + u * (-0.02057706f + u * (
                  0.02635537f + u * (-0.01647633f + u * 0.00392377f)))))));
        float dq = 0.01328592f + u * (0.00450638f + u * (-0.00472695f + u * (
                   0.03665124f + u * (-0.10288530f + u * (0.15813222f + u * (
                  -0.11533431f + u * 0.03139016f))))));
        float omr = (0.5f + (u * dq) / q) / xc;
        return float2(log(q) - 0.5f * log(xc), omr);
    }
}

// --- Window helpers (specialized by OBS_POWER and CENTRIC) ---

template<bool CENTRIC>
inline float log_prior_t(float t, float Fc, float inv_S) {
    float d = t - Fc;
    if (CENTRIC) {
        return -0.5f * d * d * inv_S + log1p_pos(exp(-2.0f * t * Fc * inv_S));
    } else {
        return -d * d * inv_S + log_i0e_f(2.0f * t * Fc * inv_S);
    }
}

template<bool CENTRIC>
inline float rho_j_t(float t, float J, float obs, float inv_sig, float Fc, float inv_S) {
    float z = (obs - J) * inv_sig;
    return log_prior_t<CENTRIC>(t, Fc, inv_S) - 0.5f * z * z;
}

template<bool CENTRIC>
inline float drho_j_t(float t, float J, float obs, float inv_sig2, float Fc, float inv_S) {
    float fc_s = Fc * inv_S;
    float meas = (obs - J) * inv_sig2;
    if (CENTRIC) {
        float y = t * fc_s;
        float ratio = (y < 1e-3f) ? (1.0f - y * y * (1.0f / 3.0f)) : (tanh(y) / y);
        return -0.5f * inv_S + 0.5f * fc_s * fc_s * ratio + meas;
    } else {
        float x = 2.0f * t * fc_s;
        return -inv_S + 2.0f * fc_s * fc_s / (0.5f + sqrt(x * x + 2.25f)) + meas;
    }
}

template<bool CENTRIC>
inline float curv_j_t(float t, float J, float inv_sig2, float Fc, float inv_S) {
    float fc_s = Fc * inv_S;
    // a2 * a2 overflows for Fc / Sigma > 4e9, so each a2 is divided first.
    float a2 = fc_s * fc_s;
    if (CENTRIC) {
        float y = t * fc_s;
        float model;
        if (y < 0.05f) {
            model = a2 * a2 * ((2.0f / 3.0f) - (8.0f / 15.0f) * y * y);
        } else {
            float th = tanh(y);
            model = (a2 / y) * (a2 / (y * y)) * (th - y * (1.0f - th * th));
        }
        return inv_sig2 + 0.25f * model;
    } else {
        float q = sqrt(4.0f * J * a2 + 2.25f);
        float p = 0.5f + q;
        return inv_sig2 + 4.0f * (a2 / q) * (a2 / (p * p));
    }
}

template<bool CENTRIC>
inline float log_h_p1(float t, float obs, float inv_2s2, float Fc, float inv_S) {
    float tc = fmax(t, 1e-30f);
    float df = obs - tc;
    float lp = log_prior_t<CENTRIC>(tc, Fc, inv_S) - df * df * inv_2s2;
    return CENTRIC ? lp : (lp + log(tc));
}

// --- Unified marginal X-ray NLL + analytical gradients ---

template<int OBS_POWER, bool CENTRIC>
inline void eval_marginal(
    device float*       out_nll,
    device float*       out_dFc,
    device float*       out_dSigma,
    device const float* obs_buf,
    device const float* sigma_buf,
    device const float* Fc_buf,
    device const float* Sigma_buf,
    device const float* gl_x,
    device const float* gl_w,
    int                 n_refl,
    int                 n_quad,
    float               n_sigma,
    uint                i)
{
    if (i >= (uint)n_refl) return;

    float obs   = obs_buf[i];
    float sigma = sigma_buf[i];
    float Fc    = Fc_buf[i];
    float Sigma = Sigma_buf[i];

    float inv_S    = 1.0f / Sigma;
    float inv_sig  = 1.0f / sigma;
    float inv_sig2 = inv_sig * inv_sig;

    float half_w, mid, shift;

    if (OBS_POWER == 1) {
        // Closed-form Laplace window in amplitude t
        float inv_2s2 = 0.5f * inv_sig2;
        float prior_a = CENTRIC ? (0.5f * inv_S) : inv_S;
        float prior_b = CENTRIC ? (Fc * inv_S) : (2.0f * Fc * inv_S);
        float a  = prior_a + inv_2s2;
        float t0 = (obs * inv_sig2 + prior_b) / (2.0f * a);
        float s  = 1.0f / sqrt(2.0f * a);
        float lo = fmax(t0 - n_sigma * s, 0.0f);
        float hi = t0 + n_sigma * s;
        half_w = 0.5f * (hi - lo);
        mid    = 0.5f * (hi + lo);
        shift  = fmax(
            log_h_p1<CENTRIC>(t0, obs, inv_2s2, Fc, inv_S),
            fmax(
                log_h_p1<CENTRIC>(obs, obs, inv_2s2, Fc, inv_S),
                log_h_p1<CENTRIC>(Fc, obs, inv_2s2, Fc, inv_S)
            )
        );
    } else {
        // Concave-in-J window search (bisect directly in t to avoid redundant sqrts)
        float lo = 0.0f;
        float hi = sqrt(fmax(fmax(Fc * Fc, obs), 0.0f));
        for (int it = 0; it < MODE_ITERS; ++it) {
            float m = 0.5f * (lo + hi);
            if (drho_j_t<CENTRIC>(m, m * m, obs, inv_sig2, Fc, inv_S) > 0.0f) {
                lo = m;
            } else {
                hi = m;
            }
        }
        float t0 = 0.5f * (lo + hi);
        float J0 = t0 * t0;
        float peak  = rho_j_t<CENTRIC>(t0, J0, obs, inv_sig, Fc, inv_S);
        float level = peak - 0.5f * n_sigma * n_sigma;
        float reach = n_sigma * sigma;
        float width = n_sigma / sqrt(curv_j_t<CENTRIC>(t0, J0, inv_sig2, Fc, inv_S));

        float J_hi = J0 + width;
        for (int it = 0; it < EDGE_ITERS; ++it) {
            float t_h = sqrt(J_hi);
            float gap = rho_j_t<CENTRIC>(t_h, J_hi, obs, inv_sig, Fc, inv_S) - level;
            float slope = fmin(drho_j_t<CENTRIC>(t_h, J_hi, obs, inv_sig2, Fc, inv_S), -1e-30f);
            J_hi = clamp(J_hi - gap / slope, J0, J0 + reach);
        }

        float J_min = fmax(J0 - reach, 0.0f);
        float J_lo  = fmax(J0 - width, 0.0f);
        for (int it = 0; it < EDGE_ITERS; ++it) {
            float t_l = sqrt(J_lo);
            float gap = rho_j_t<CENTRIC>(t_l, J_lo, obs, inv_sig, Fc, inv_S) - level;
            float slope = fmax(drho_j_t<CENTRIC>(t_l, J_lo, obs, inv_sig2, Fc, inv_S), 1e-30f);
            J_lo = clamp(J_lo - gap / slope, J_min, J0);
        }

        float t_lo = sqrt(J_lo);
        float t_hi = sqrt(J_hi);
        half_w = 0.5f * (t_hi - t_lo);
        mid    = 0.5f * (t_hi + t_lo);
        shift  = CENTRIC ? peak : (peak + log(fmax(t_hi, 1e-30f)));
    }

    // Shared Gauss-Legendre quadrature + analytical gradients
    float acc = 0.0f;
    float acc_dFc = 0.0f;
    float acc_dS  = 0.0f;
    float two_inv_S = 2.0f * inv_S;
    float inv_S2 = inv_S * inv_S;

    for (int k = 0; k < n_quad; ++k) {
        float t = fmax(mid + half_w * gl_x[k], 1e-30f);
        float d = t - Fc;
        float pred = (OBS_POWER == 1) ? t : (t * t);
        float z = (obs - pred) * inv_sig;
        float log_meas = -0.5f * z * z;

        if (CENTRIC) {
            float e2y = exp(-2.0f * t * Fc * inv_S);
            float log_h = -0.5f * d * d * inv_S + log1p_pos(e2y) + log_meas;
            float wt = gl_w[k] * exp(log_h - shift);
            float p = e2y / (1.0f + e2y);
            acc += wt;
            acc_dFc += wt * ((d - 2.0f * t * p) * inv_S);
            acc_dS  += wt * ((0.5f * d * d + 2.0f * t * Fc * p) * inv_S2);
        } else {
            float2 b = log_i0e_and_omr(t * Fc * two_inv_S);
            float log_h = -d * d * inv_S + b.x + log_meas + log(t);
            float wt = gl_w[k] * exp(log_h - shift);
            acc += wt;
            acc_dFc += wt * (two_inv_S * (d - t * b.y));
            acc_dS  += wt * ((d * d + 2.0f * t * Fc * b.y) * inv_S2);
        }
    }

    float c = CENTRIC
        ? (-0.5f * (LOG_2PI + log(Sigma)) - 0.5f * LOG_2PI - log(sigma))
        : (LOG_2 - log(Sigma) - 0.5f * LOG_2PI - log(sigma));
    out_nll[i] = -(log(acc) + log(half_w) + shift + c);
    float inv_acc = 1.0f / acc;
    out_dFc[i]    = -acc_dFc * inv_acc;
    out_dSigma[i] = -acc_dS * inv_acc + (CENTRIC ? 0.5f * inv_S : inv_S);
}

#define DEFINE_MARGINAL_KERNEL(NAME, OBS_POWER, CENTRIC) \
kernel void NAME(                                        \
    device float*       out_nll     [[buffer(0)]],       \
    device float*       out_dFc     [[buffer(1)]],       \
    device float*       out_dSigma  [[buffer(2)]],       \
    device const float* obs_buf     [[buffer(3)]],       \
    device const float* sigma_buf   [[buffer(4)]],       \
    device const float* Fc_buf      [[buffer(5)]],       \
    device const float* Sigma_buf   [[buffer(6)]],       \
    device const float* gl_x        [[buffer(7)]],       \
    device const float* gl_w        [[buffer(8)]],       \
    constant int&       n_refl      [[buffer(9)]],       \
    constant int&       n_quad      [[buffer(10)]],      \
    constant float&     n_sigma     [[buffer(11)]],      \
    uint i [[thread_position_in_grid]])                  \
{                                                        \
    eval_marginal<OBS_POWER, CENTRIC>(                   \
        out_nll, out_dFc, out_dSigma,                    \
        obs_buf, sigma_buf, Fc_buf, Sigma_buf,           \
        gl_x, gl_w, n_refl, n_quad, n_sigma, i);         \
}

DEFINE_MARGINAL_KERNEL(marginal_p1_acentric, 1, false)
DEFINE_MARGINAL_KERNEL(marginal_p1_centric,  1, true)
DEFINE_MARGINAL_KERNEL(marginal_p2_acentric, 2, false)
DEFINE_MARGINAL_KERNEL(marginal_p2_centric,  2, true)
"""

_lib = None
_lib_failed = False
_lib_error: Optional[Tuple[str, str]] = None

_KERNEL_NAMES = {
    (1, False): "marginal_p1_acentric",
    (1, True): "marginal_p1_centric",
    (2, False): "marginal_p2_acentric",
    (2, True): "marginal_p2_centric",
}


def _mps_shader_supported() -> bool:
    return (
        hasattr(torch, "mps")
        and hasattr(torch.mps, "compile_shader")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    )


def _get_lib():
    global _lib, _lib_failed, _lib_error
    if _lib is not None:
        return _lib
    if _lib_failed:
        return None
    if not _mps_shader_supported():
        _lib_failed = True
        _lib_error = ("torch.mps.compile_shader unavailable or MPS not available", "")
        return None
    try:
        _lib = torch.mps.compile_shader(MSL_SOURCE)
    except Exception as exc:  # noqa: BLE001
        _lib_failed = True
        _lib_error = (f"{type(exc).__name__}: {exc}", traceback.format_exc())
        return None
    return _lib


def why_unavailable() -> Optional[str]:
    """``None`` if the shaders compile and MPS is present, else why they cannot run."""
    if _get_lib() is not None:
        return None
    reason = _lib_error[0] if _lib_error else "unknown reason"
    return f"the Metal X-ray ML kernels are not available ({reason})"


class _MarginalXrayMPS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, obs, sigma, Fc, Sigma, kernel_name: str, n_quad: int, n_sigma: float):
        obs, sigma, Fc, Sigma = dense(obs, sigma, Fc, Sigma)
        n = obs.numel()
        out_nll = torch.empty_like(obs)
        out_dFc = torch.empty_like(obs)
        out_dSigma = torch.empty_like(obs)
        if n > 0:
            gl_x, gl_w = _gl_nodes(n_quad, obs.dtype, obs.device)
            getattr(_get_lib(), kernel_name)(
                out_nll,
                out_dFc,
                out_dSigma,
                obs,
                sigma,
                Fc,
                Sigma,
                gl_x.contiguous(),
                gl_w.contiguous(),
                int(n),
                int(n_quad),
                float(n_sigma),
                threads=[n],
            )
        ctx.save_for_backward(out_dFc, out_dSigma)
        return out_nll

    @staticmethod
    @first_order_only
    def backward(ctx, grad_out):
        dFc, dSigma = ctx.saved_tensors
        g_Fc = grad_out * dFc if ctx.needs_input_grad[2] else None
        g_Sigma = grad_out * dSigma if ctx.needs_input_grad[3] else None
        return None, None, g_Fc, g_Sigma, None, None, None


def marginal_xray_nll_mps(
    obs: torch.Tensor,
    sigma: torch.Tensor,
    Fc: torch.Tensor,
    Sigma: torch.Tensor,
    obs_power: int,
    centric: bool,
    n_quad: int,
    n_sigma: float,
) -> torch.Tensor:
    """MPS row of the tables in :mod:`torchref.base.targets._marginal`.

    Arguments as :func:`torchref.base.targets._marginal.marginal_nll`; the four tensors must
    be float32 and share one shape. First-order only.
    """
    kernel_name = _KERNEL_NAMES[(int(obs_power), bool(centric))]
    return _MarginalXrayMPS.apply(
        obs, sigma, Fc, Sigma, kernel_name, int(n_quad), float(n_sigma)
    )
