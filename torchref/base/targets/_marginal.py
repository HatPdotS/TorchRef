"""Shared backend dispatch for the unified ``marginal_xray_nll`` primitive."""

from __future__ import annotations

from typing import Optional

import torch

from torchref.utils.backends import force_portable

from ._dispatch import use_triton


def try_fused_marginal_nll(
    obs: torch.Tensor,
    sigma: torch.Tensor,
    Fc: torch.Tensor,
    Sigma: torch.Tensor,
    *,
    obs_power: int,
    centric: bool,
    n_quad: int,
    n_sigma: float,
    mps_only: bool = False,
) -> Optional[torch.Tensor]:
    """Run the fused Metal / Triton / Rust ``marginal_xray_nll`` kernel if eligible.

    Returns ``None`` when eager execution is required (float64, portable mode,
    mismatched shapes, gradients requested wrt ``obs``/``sigma``, or no fused backend
    available for the tensor's device).
    """
    if (
        force_portable()
        or obs.dtype is not torch.float32  # dtype-ok: backend capability check
        or sigma.dtype is not torch.float32  # dtype-ok: backend capability check
        or Fc.dtype is not torch.float32  # dtype-ok: backend capability check
        or Sigma.dtype is not torch.float32  # dtype-ok: backend capability check
        or not (obs.shape == sigma.shape == Fc.shape == Sigma.shape)
        or obs.requires_grad
        or sigma.requires_grad
    ):
        return None

    dev_type = obs.device.type
    if dev_type == "mps":
        from .mps.xray_ml import marginal_xray_nll_mps, why_unavailable

        if why_unavailable() is None:
            return marginal_xray_nll_mps(
                obs, sigma, Fc, Sigma, obs_power, centric, n_quad, n_sigma
            )
        return None
    if mps_only:
        return None
    if dev_type == "cuda" and use_triton(obs, sigma, Fc, Sigma):
        from .triton.xray_ml import marginal_xray_nll_triton

        return marginal_xray_nll_triton(
            obs, sigma, Fc, Sigma, obs_power, centric, n_quad, n_sigma
        )
    if dev_type == "cpu":
        from .native_xray_ml import has_native_xray_ml, marginal_xray_nll_native

        if has_native_xray_ml():
            return marginal_xray_nll_native(
                obs, sigma, Fc, Sigma, obs_power, centric, n_quad, n_sigma
            )
    return None
