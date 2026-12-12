"""Metal (MPS) fused kernels for X-ray ML quadrature targets."""

from .xray_ml import marginal_xray_nll_mps, why_unavailable

__all__ = [
    "marginal_xray_nll_mps",
    "why_unavailable",
]
