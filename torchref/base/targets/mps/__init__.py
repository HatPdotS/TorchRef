"""Metal (MPS) kernels for target math: the marginal X-ray likelihood."""

from .xray_ml import marginal_xray_nll_mps, why_unavailable

__all__ = [
    "marginal_xray_nll_mps",
    "why_unavailable",
]
