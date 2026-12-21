"""Model-independent overall scaler with a multiplicative Babinet bulk-solvent term.

The exponential bulk-solvent form of Moews & Kretsinger (1975), *J. Mol. Biol.* **91**,
201-225, and Tronrud (1997), *Methods Enzymol.* **277**, 306-319::

    F_model(h) = K * exp(-2 pi^2 s^T U s)
                 * (1 - k_sol * exp(-B_sol * (sin(theta) / lambda)^2)) * F_calc(h)

By Babinet's principle the solvent scatters at low resolution like the macromolecule
with the sign reversed, so the term needs ``F_calc`` alone: no mask and no atomic
model. :class:`~torchref.scaling.solvent.SolventModel` is the mask-based alternative;
the two describe the same solvent and are not combined.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional, Tuple

import torch
import torch.nn as nn

from torchref.config import get_float_dtype
from torchref.scaling.scaler_base import ScalerBase

if TYPE_CHECKING:
    from torchref.io import ReflectionData
    from torchref.scaling.solvent import SolventModel

#: Open intervals the Babinet parameters are confined to; ``B_sol`` in Å². At
#: ``k_sol = 1`` the solvent cancels the macromolecule completely at ``s = 0``; beyond
#: it the factor would change sign.
K_BABINET_BOUNDS = (1e-4, 1.0)
B_BABINET_BOUNDS = (1.0, 500.0)
_LOG_B_BOUNDS = tuple(math.log(b) for b in B_BABINET_BOUNDS)

#: Largest ``|raw|`` a fit starts from, i.e. 5 % of the interval away from either end.
_RAW_START_MAX = 2.0

_SOLVENT_REFUSED = (
    "BabinetScaler already models the bulk solvent, so a mask-based solvent would be "
    "counted twice; use ScalerBase or Scaler with a SolventModel."
)


def _to_interval(raw: torch.Tensor, bounds: Tuple[float, float]) -> torch.Tensor:
    """Map an unbounded ``raw`` smoothly and monotonically into ``bounds``.

    Algebraic rather than logistic: its slope falls off as ``raw**-3``, not
    exponentially, so an overshooting line search does not land on a flat plateau.
    ``hypot`` keeps a large ``raw`` from overflowing in float32.
    """
    lo, hi = bounds
    unit = 0.5 * (1.0 + raw / torch.hypot(raw, torch.ones_like(raw)))
    return lo + (hi - lo) * unit


def _from_interval(value: float, bounds: Tuple[float, float]) -> float:
    """Inverse of :func:`_to_interval`, for a value strictly inside ``bounds``."""
    lo, hi = bounds
    t = 2.0 * (value - lo) / (hi - lo) - 1.0
    return t / math.sqrt(1.0 - t * t)


class BabinetScaler(ScalerBase):
    """:class:`~torchref.scaling.scaler_base.ScalerBase` with a Babinet solvent factor.

    ``F_calc`` is multiplied by :meth:`babinet_factor` as well as by the isotropic and
    anisotropic scales. The factor is part of :meth:`forward`,
    :meth:`multiplicative_scale`, :meth:`calc_initial_scale` and :meth:`refine_lbfgs`;
    :meth:`get_scale` still summarises the isotropic scale alone. The Babinet
    parameters exist from construction, so unlike the other components the factor also
    applies before :meth:`initialize`.

    A mask-based solvent is refused, because it would count the solvent twice.

    Parameters
    ----------
    data : ReflectionData, optional
        ReflectionData object with observed data. ``None`` builds an empty shell
        for a later :meth:`set_data` and :meth:`initialize`.
    nbins : int, default 20
        Number of resolution bins used to seed ``c_iso``.
    n_iso_coeff : int, default 1
        Number of Chebyshev terms in the isotropic scale. The default is a single
        global scale, because higher terms are partly degenerate with the Babinet
        falloff.
    k_babinet_init : float, default 0.75
        Initial solvent scale ``k_sol``, dimensionless (the ratio of solvent to
        macromolecular density), strictly inside :data:`K_BABINET_BOUNDS`. Not
        comparable to the ``k_sol`` of a mask model, which is a density in e/Å³.
    b_babinet_init : float, default 200.0
        Initial solvent B-factor ``B_sol`` in Å², strictly inside
        :data:`B_BABINET_BOUNDS`.
    device : torch.device, optional
        Computation device; defaults to ``data``'s, else the configured default.

    Attributes
    ----------
    raw_k_babinet, raw_b_babinet : torch.nn.Parameter
        Unbounded parameters behind ``k_sol`` and ``log(B_sol)``; read the physical
        values from :meth:`k_babinet` and :meth:`b_babinet`.

    Raises
    ------
    ValueError
        If an initial value is not strictly inside its bounds.
    """

    def __init__(
        self,
        data: Optional["ReflectionData"] = None,
        nbins: int = 20,
        n_iso_coeff: int = 1,
        k_babinet_init: float = 0.75,
        b_babinet_init: float = 200.0,
        device: Optional[torch.device] = None,
    ):
        """See the class docstring."""
        for name, value, (lo, hi) in (
            ("k_babinet_init", k_babinet_init, K_BABINET_BOUNDS),
            ("b_babinet_init", b_babinet_init, B_BABINET_BOUNDS),
        ):
            if not lo < value < hi:
                raise ValueError(
                    f"{name} must lie strictly between {lo} and {hi}, got {value}"
                )
        super().__init__(
            data=data, nbins=nbins, n_iso_coeff=n_iso_coeff, device=device
        )
        self._k_babinet_init = float(k_babinet_init)
        self._b_babinet_init = float(b_babinet_init)
        self.raw_k_babinet = nn.Parameter(
            torch.zeros((), dtype=get_float_dtype(), device=self.device)
        )
        self.raw_b_babinet = nn.Parameter(torch.zeros_like(self.raw_k_babinet))
        self.reset_babinet()

    def reset_babinet(self) -> None:
        """Set the Babinet parameters back to their initial values, in place."""
        with torch.no_grad():
            self.raw_k_babinet.fill_(
                _from_interval(self._k_babinet_init, K_BABINET_BOUNDS)
            )
            self.raw_b_babinet.fill_(
                _from_interval(math.log(self._b_babinet_init), _LOG_B_BOUNDS)
            )

    def k_babinet(self) -> torch.Tensor:
        """Solvent scale ``k_sol``, within :data:`K_BABINET_BOUNDS`."""
        return _to_interval(self.raw_k_babinet, K_BABINET_BOUNDS)

    def b_babinet(self) -> torch.Tensor:
        """Solvent B-factor ``B_sol`` in Å², within :data:`B_BABINET_BOUNDS`."""
        return torch.exp(_to_interval(self.raw_b_babinet, _LOG_B_BOUNDS))

    def babinet_factor(self) -> torch.Tensor:
        """Per-reflection factor ``1 - k_sol * exp(-B_sol * (sin(theta)/lambda)^2)``.

        Returns
        -------
        torch.Tensor
            Shape ``(N,)`` over the scaler's full reflection list, in ``(0, 1)``:
            smallest at low resolution, approaching 1 at high resolution.

        Raises
        ------
        RuntimeError
            If no data is attached.
        """
        if self._s_half_sq is None:
            raise RuntimeError("No reflection data attached; call set_data() first.")
        return 1.0 - self.k_babinet() * torch.exp(-self.b_babinet() * self._s_half_sq)

    def initialize(self, fcalc: torch.Tensor) -> "BabinetScaler":
        """Reset the Babinet parameters, then create ``c_iso`` and ``U`` from ``fcalc``.

        Parameters
        ----------
        fcalc : torch.Tensor
            Complex calculated structure factors, shape ``(N,)``.

        Returns
        -------
        BabinetScaler
            Self, for method chaining.
        """
        self.reset_babinet()
        super().initialize(fcalc)
        return self

    def calc_initial_scale(self, fcalc: torch.Tensor) -> nn.Parameter:
        """Seed ``c_iso`` from ``fcalc`` with the current Babinet factor applied.

        See :meth:`~torchref.scaling.scaler_base.ScalerBase.calc_initial_scale`.
        """
        with torch.no_grad():
            return super().calc_initial_scale(fcalc * self.babinet_factor())

    def multiplicative_scale(self) -> torch.Tensor:
        """Per-reflection factor taking ``F_calc`` to the observed scale.

        ``K * anisotropy * babinet_factor``, which is everything :meth:`forward`
        applies: the Babinet term is multiplicative, so observed amplitudes divided by
        this are on the scale of the solvent-free ``F_calc``.

        Returns
        -------
        torch.Tensor
            Shape ``(N,)`` over the scaler's full reflection list, detached.
        """
        return super().multiplicative_scale() * self.babinet_factor().detach()

    def refine_lbfgs(self, fcalc: torch.Tensor, *args, **kwargs) -> dict:
        """Refine the scales and the Babinet parameters with L-BFGS on the work set.

        Arguments and return value are those of
        :meth:`~torchref.scaling.scaler_base.ScalerBase.refine_lbfgs`.
        """
        # A previous fit may have driven a parameter to its bound, where the slope of
        # the map vanishes and this fit could not bring it back.
        with torch.no_grad():
            for raw in (self.raw_k_babinet, self.raw_b_babinet):
                raw.clamp_(-_RAW_START_MAX, _RAW_START_MAX)
        return super().refine_lbfgs(fcalc, *args, **kwargs)

    def set_solvent_model(self, solvent_model: "SolventModel") -> None:
        """Refuse a mask-based solvent model.

        Raises
        ------
        NotImplementedError
            Always: the Babinet factor already accounts for the bulk solvent.
        """
        raise NotImplementedError(_SOLVENT_REFUSED)

    def forward(
        self,
        fcalc: torch.Tensor,
        f_sol_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply the Babinet factor, isotropic scale and anisotropy to ``fcalc``.

        Parameters
        ----------
        fcalc : torch.Tensor
            Complex calculated structure factors, shape ``(N,)`` or ``(B, N)``. ``N``
            is the full reflection count, or that of the data's masked subset; see
            :meth:`~torchref.scaling.scaler_base.ScalerBase.forward`.
        f_sol_override : None
            Present for signature compatibility; must be ``None``.

        Returns
        -------
        torch.Tensor
            Scaled complex structure factors, same shape as ``fcalc``.

        Raises
        ------
        NotImplementedError
            If ``f_sol_override`` is given.
        """
        if f_sol_override is not None:
            raise NotImplementedError(_SOLVENT_REFUSED)
        factor = self.babinet_factor()
        if fcalc.shape[-1] != factor.shape[0]:
            factor = factor[self._data.masks().to(torch.bool)]
        return super().forward(fcalc * factor)


__all__ = ["BabinetScaler", "B_BABINET_BOUNDS", "K_BABINET_BOUNDS"]
