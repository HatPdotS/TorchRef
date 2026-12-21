"""Native CPU kernel (``torchref-kernels``) for the marginal X-ray likelihood.

The autograd wrapper around ``kernels/src/xray_ml.rs``, float32 only. The forward computes
the NLL and both gradients in one pass; the backward only multiplies.
"""

from __future__ import annotations

from typing import Optional

import torch

from torchref.utils import native

from ._dispatch import dense, first_order_only
from .xray_ml_full import _gl_nodes

_ENTRY_POINT = "marginal_xray_nll_f32"


def why_unavailable() -> Optional[str]:
    """``None`` if the kernel is usable, else why it is not.

    ``torchref-kernels`` releases older than this kernel satisfy the ABI check, so the entry
    point is looked up by name.
    """
    reason = native.why_unavailable()
    if reason is None and not hasattr(native.native(), _ENTRY_POINT):
        version = native.build_info()["version"]
        reason = f"torchref-kernels {version} has no {_ENTRY_POINT}; install a newer one"
    if reason is None:
        return None
    return f"the fused CPU X-ray likelihood kernel is not available: {reason}"


class _MarginalXrayNative(torch.autograd.Function):
    @staticmethod
    def forward(ctx, obs, sigma, Fc, Sigma, obs_power, centric, n_quad, n_sigma):
        obs, sigma, Fc, Sigma = dense(obs, sigma, Fc, Sigma)
        nll, dFc, dSigma = (torch.empty_like(obs) for _ in range(3))
        gl_x, gl_w = dense(*_gl_nodes(n_quad, obs.dtype, obs.device))
        buffers = {
            "out_nll": nll,
            "out_dFc": dFc,
            "out_dSigma": dSigma,
            "obs": obs,
            "sigma": sigma,
            "Fc": Fc,
            "Sigma": Sigma,
            "gl_x": gl_x,
            "gl_w": gl_w,
        }
        f32 = torch.float32  # dtype-ok: the kernel's fixed scalar type
        getattr(native.native(), _ENTRY_POINT)(
            *(native.buf(t, f32, name) for name, t in buffers.items()),
            obs_power,
            centric,
            n_sigma,
            native.num_threads(),
        )
        ctx.save_for_backward(dFc, dSigma)
        return nll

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
    """CPU row of :data:`torchref.base.targets._marginal.MARGINAL_BACKENDS`.

    Arguments as :func:`torchref.base.targets._marginal.marginal_nll`; the four tensors must
    be float32 and share one shape. First-order only.
    """
    return _MarginalXrayNative.apply(
        obs, sigma, Fc, Sigma, obs_power, centric, n_quad, n_sigma
    )
