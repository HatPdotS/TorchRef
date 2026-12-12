"""Model-independent overall scaler with a multiplicative Babinet bulk-solvent term.

Implements the classic overall-scaling form (Moews & Kretsinger 1975; Tronrud 1997):

    F_model(h) = K_iso(h) * exp(-2 pi^2 s^T U s)
                 * (1 - k_sol * exp(-B_sol * (sin(theta) / lambda)^2)) * F_calc(h)

Unlike :class:`~torchref.scaling.solvent.SolventModel`, Babinet bulk solvent needs no
real-space mask or atomic model, making :class:`BabinetScaler` fast, differentiable,
and usable whenever only calculated structure factors ``F_calc`` are available.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn

from torchref.config import get_float_dtype
from torchref.scaling.scaler_base import ScalerBase

if TYPE_CHECKING:
    from torchref.io import ReflectionData

#: Physical bounds on Babinet bulk-solvent parameters.
K_BABINET_BOUNDS = (1e-4, 1.0)
B_BABINET_BOUNDS = (1.0, 500.0)


class BabinetScaler(ScalerBase):
    """Model-independent scaler combining isotropic scale, anisotropy and Babinet solvent.

    Extends :class:`~torchref.scaling.scaler_base.ScalerBase` by multiplying
    ``F_calc`` with ``1 - k_sol * exp(-B_sol * (sin(theta)/lambda)^2)`` before
    applying the isotropic scale and anisotropic correction. Both Babinet
    parameters are stored in log space (``log_k_babinet``, ``log_b_babinet``)
    so they stay positive and share O(1) conditioning with ``c_iso`` and ``U``
    under :meth:`~torchref.scaling.scaler_base.ScalerBase.refine_lbfgs`.

    Parameters
    ----------
    data : ReflectionData, optional
        ReflectionData object with observed data. ``None`` builds an empty shell
        for a later :meth:`set_data` and :meth:`initialize`.
    nbins : int, default 20
        Number of resolution bins used to seed ``c_iso``.
    n_iso_coeff : int, default 1
        Number of Chebyshev terms in the isotropic scale. Defaults to ``1`` (a
        single global scale ``K``) because higher-order isotropic polynomials
        are partially degenerate with the Babinet resolution falloff.
    k_babinet_init : float, default 0.35
        Initial Babinet solvent scale ``k_sol`` in ``(0, 1]``.
    b_babinet_init : float, default 46.0
        Initial Babinet solvent B-factor ``B_sol`` in Å² (positive).
    device : torch.device, optional
        Computation device; defaults to ``data``'s, else the configured default.

    Attributes
    ----------
    log_k_babinet : torch.nn.Parameter
        Log of the Babinet solvent scale ``k_sol``.
    log_b_babinet : torch.nn.Parameter
        Log of the Babinet solvent B-factor ``B_sol`` (Å²).
    """

    def __init__(
        self,
        data: Optional["ReflectionData"] = None,
        nbins: int = 20,
        n_iso_coeff: int = 1,
        k_babinet_init: float = 0.35,
        b_babinet_init: float = 46.0,
        device: Optional[torch.device] = None,
    ):
        if k_babinet_init <= 0.0:
            raise ValueError(f"k_babinet_init must be positive, got {k_babinet_init}")
        if b_babinet_init <= 0.0:
            raise ValueError(f"b_babinet_init must be positive, got {b_babinet_init}")

        super().__init__(
            data=data,
            nbins=nbins,
            n_iso_coeff=n_iso_coeff,
            device=device,
        )
        self._k_babinet_init = float(k_babinet_init)
        self._b_babinet_init = float(b_babinet_init)

        param_dtype = (
            self._s_half_sq.dtype
            if self._s_half_sq is not None
            else get_float_dtype()
        )
        self.log_k_babinet = nn.Parameter(
            torch.tensor(
                math.log(self._k_babinet_init),
                dtype=param_dtype,
                device=self.device,
            )
        )
        self.log_b_babinet = nn.Parameter(
            torch.tensor(
                math.log(self._b_babinet_init),
                dtype=param_dtype,
                device=self.device,
            )
        )

    def k_babinet(self) -> torch.Tensor:
        """Babinet bulk-solvent scale ``k_sol``, clamped to :data:`K_BABINET_BOUNDS`."""
        lo, hi = K_BABINET_BOUNDS
        return torch.exp(
            self.log_k_babinet.clamp(min=math.log(lo), max=math.log(hi))
        )

    def b_babinet(self) -> torch.Tensor:
        """Babinet bulk-solvent B-factor ``B_sol`` in Å², clamped to :data:`B_BABINET_BOUNDS`."""
        lo, hi = B_BABINET_BOUNDS
        return torch.exp(
            self.log_b_babinet.clamp(min=math.log(lo), max=math.log(hi))
        )

    def babinet_factor(
        self, s_half_sq: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Multiplicative factor ``1 - k_sol * exp(-B_sol * (sin(theta)/lambda)^2)``.

        Approaches ``1`` at high resolution and drops below ``1`` at low
        resolution where bulk solvent opposes macromolecular scattering.

        Parameters
        ----------
        s_half_sq : torch.Tensor, optional
            ``(sin(theta)/lambda)^2`` in Å⁻² per reflection. Defaults to the
            precomputed buffer from the attached data.

        Returns
        -------
        torch.Tensor
            Real multiplicative factor per reflection, same shape as
            ``s_half_sq``.
        """
        if s_half_sq is None:
            if self._s_half_sq is None:
                raise RuntimeError(
                    "No reflection data attached; call set_data() or pass s_half_sq."
                )
            s_half_sq = self._s_half_sq
        s_half_sq = s_half_sq.to(
            device=self.log_k_babinet.device, dtype=self.log_k_babinet.dtype
        )
        return 1.0 - self.k_babinet() * torch.exp(-self.b_babinet() * s_half_sq)

    def reset_babinet(self) -> None:
        """Reset ``log_k_babinet`` and ``log_b_babinet`` to their initial values."""
        with torch.no_grad():
            self.log_k_babinet.fill_(math.log(self._k_babinet_init))
            self.log_b_babinet.fill_(math.log(self._b_babinet_init))

    def initialize(self, fcalc: torch.Tensor) -> "BabinetScaler":
        """Create ``c_iso`` and ``U`` from ``fcalc`` and reset the Babinet parameters.

        Parameters
        ----------
        fcalc : torch.Tensor
            Complex calculated structure factors, shape ``(n_reflections,)``.

        Returns
        -------
        BabinetScaler
            Self, for method chaining.
        """
        super().initialize(fcalc)
        self.reset_babinet()
        return self

    def forward(
        self,
        fcalc: torch.Tensor,
        f_sol_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply Babinet bulk solvent, isotropic scale and anisotropy to ``fcalc``.

        Parameters
        ----------
        fcalc : torch.Tensor
            Calculated complex structure factors, shape ``(N,)`` or ``(B, N)``.
            ``N`` matching the full reflection count uses all reflections; any
            other ``N`` is treated as the data's masked subset, matching
            :meth:`~torchref.scaling.scaler_base.ScalerBase.forward`.
        f_sol_override : torch.Tensor, optional
            Forwarded unchanged to :meth:`ScalerBase.forward`.

        Returns
        -------
        torch.Tensor
            Scaled complex structure factors, same shape as ``fcalc``.
        """
        if self._s_half_sq is not None and self.bins is not None:
            n_full = len(self.bins)
            n_fcalc = fcalc.shape[-1]
            if n_fcalc == n_full:
                s_half_sq = self._s_half_sq
            else:
                mask = self._data.masks().to(torch.bool)
                s_half_sq = self._s_half_sq[mask]
            factor = self.babinet_factor(s_half_sq)
            fcalc = fcalc * factor
        return super().forward(fcalc, f_sol_override=f_sol_override)


__all__ = ["BabinetScaler", "B_BABINET_BOUNDS", "K_BABINET_BOUNDS"]
