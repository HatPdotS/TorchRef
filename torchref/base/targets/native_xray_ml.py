"""Native CPU (Rust ``torchref-kernels``) autograd wrapper for ``marginal_xray_nll``."""

from __future__ import annotations

import torch

from torchref.base.targets._dispatch import dense, first_order_only
from torchref.base.targets.xray_ml_full import _gl_nodes
from torchref.utils.native import buf, native


def has_native_xray_ml() -> bool:
    """True iff the loaded ``torchref-kernels`` build exports ``marginal_xray_nll_f32``."""
    mod = native()
    return mod is not None and hasattr(mod, "marginal_xray_nll_f32")


class _MarginalXrayNative(torch.autograd.Function):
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
        obs, sigma, Fc, Sigma = dense(obs, sigma, Fc, Sigma)
        n = obs.numel()
        out_nll = torch.empty_like(obs)
        out_dFc = torch.empty_like(obs)
        out_dSigma = torch.empty_like(obs)
        if n > 0:
            gl_x, gl_w = _gl_nodes(n_quad, obs.dtype, obs.device)
            gl_x, gl_w = dense(gl_x, gl_w)
            f32 = torch.float32  # dtype-ok: marginal_xray_nll_f32 Rust kernel ABI contract
            native().marginal_xray_nll_f32(
                buf(out_nll, f32, "out_nll"),
                buf(out_dFc, f32, "out_dFc"),
                buf(out_dSigma, f32, "out_dSigma"),
                buf(obs, f32, "obs"),
                buf(sigma, f32, "sigma"),
                buf(Fc, f32, "Fc"),
                buf(Sigma, f32, "Sigma"),
                buf(gl_x, f32, "gl_x"),
                buf(gl_w, f32, "gl_w"),
                int(obs_power),
                bool(centric),
                float(n_sigma),
                int(torch.get_num_threads()),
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


def marginal_xray_nll_native(
    obs: torch.Tensor,
    sigma: torch.Tensor,
    Fc: torch.Tensor,
    Sigma: torch.Tensor,
    obs_power: int,
    centric: bool,
    n_quad: int,
    n_sigma: float,
) -> torch.Tensor:
    """Unified Rust CPU kernel for ``ml_full`` (``obs_power=1``) and ``ml_i`` (``obs_power=2``)."""
    return _MarginalXrayNative.apply(
        obs, sigma, Fc, Sigma, int(obs_power), bool(centric), int(n_quad), float(n_sigma)
    )
