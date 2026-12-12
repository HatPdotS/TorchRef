"""``--xray-mode ml_i``: the intensity ML target, marginalising the intensity error."""

from dataclasses import dataclass, replace

import torch

from torchref.base.targets.xray_likelihoods import complex_var_from_beta
from torchref.base.targets.xray_ml_intensity import (
    ml_intensity_nll_per_refl,
    twin_moment_match,
)

from .ml_full import MLFullXrayTarget
from .observable import IntensityObservableMixin
from .sigma_a import SigmaALossInputs


class MLIntensityXrayTarget(IntensityObservableMixin, MLFullXrayTarget):
    """Rice (x) Gaussian-on-intensity, marginalised over the error-free amplitude.

    The intensity counterpart of :class:`~.ml_full.MLFullXrayTarget` and the only
    sigma_A row that reads ``I_obs`` / ``sigma(I)``: the model error is the same Rice
    density about ``alpha * |F_calc|`` at variance ``epsilon * beta_model``, and the
    measurement error is a Gaussian on the measured intensity instead of on a
    French-Wilson amplitude. A negative ``I_obs`` is therefore fitted as measured,
    with its own sigma, and the weak reflections keep the information the
    amplitude conversion's prior would otherwise replace.

    ``alpha`` and ``beta_model`` still come from the shared estimator, which is fed
    the dataset's corrected **amplitudes**: sigma_A is a statement about the model,
    and one definition of it has to serve every row for the rows to be comparable.
    Reported R-factors stay on amplitudes for the same reason.

    Inherits ``ml_full``'s two choices -- ``beta_model`` rather than the total
    ``beta``, since the measurement error is integrated here, and the cached parity
    split -- and replaces only the likelihood. Costs more than ``ml_full``: neither
    parity has a closed form, and each call also locates its integration window.

    Raises
    ------
    ValueError
        At construction, if the dataset carries no intensity column.
    """

    def _per_refl(self, ctx) -> torch.Tensor:
        """Per-reflection intensity NLL on ``ctx``'s subset.

        ``ctx.F_calc`` is already ``alpha * |F_calc|`` and ``ctx.Sigma`` already
        ``epsilon * beta_model``; the corrected intensities are read from the same
        subset view, so they are on that scale.
        """
        sub = ctx.sub
        dtype = ctx.F_calc.dtype
        return ml_intensity_nll_per_refl(
            sub.I.to(dtype),
            sub.sigI.to(dtype),
            ctx.F_calc,
            ctx.Sigma,
            ctx.centric,
            idx=self._parity(sub),
        )


@dataclass(frozen=True)
class _TwinLossInputs(SigmaALossInputs):
    """:class:`SigmaALossInputs` plus each reflection's twin mate, compact on ``sub``.

    ``A_own``/``A_mate`` are the per-domain centres ``alpha |F_calc|`` at ``h`` and at
    ``T h``, ``S_mate`` and ``centric_mate`` the mate's variance and parity, ``a`` the
    twin fraction. ``Sigma`` and ``centric`` are the reflection's own.
    """

    A_own: torch.Tensor = None
    A_mate: torch.Tensor = None
    S_mate: torch.Tensor = None
    centric_mate: torch.Tensor = None
    a: float = 0.0


class MLIntensityTwinXrayTarget(MLIntensityXrayTarget):
    """``ml_i`` for a two-domain twin: the twinned true intensity, moment-matched.

    The observed intensity is ``(1 - a) J1 + a J2 +`` measurement error, with ``J1`` and
    ``J2`` the error-free intensities of the two domains, each Rice about
    ``alpha |F_calc|`` at its own reflection (``h`` and ``T h``) and independent given
    the model. :func:`~torchref.base.targets.xray_ml_intensity.twin_moment_match`
    replaces the mixture by the one Rice with its mean and variance, and the ``ml_i``
    likelihood is evaluated on that, at ``ml_i``'s cost. Exact at ``a = 0``.

    ``alpha`` and ``beta`` come from the shared estimator fed the twinned amplitude
    the scaler returns. That prediction has the mixture's mean, which is what the
    estimator fits, so ``beta`` estimates the per-domain model error.

    Raises
    ------
    TypeError
        At the first evaluation, if the scaler is not a
        :class:`~torchref.scaling.twin.TwinScaler`.
    """

    supports_twinning = True

    def _loss_inputs(self, fcalc=None, sub=None) -> _TwinLossInputs:
        """The parent's inputs, plus the mates' centres, variances and parities."""
        ctx = super()._loss_inputs(fcalc=fcalc, sub=sub)
        scaler = self._scaler
        if not hasattr(scaler, "untwinned"):
            raise TypeError(
                f"{type(self).__name__} needs a TwinScaler (set a twin law), got "
                f"{type(scaler).__name__}; use 'ml_i' for untwinned data"
            )
        if fcalc is None:
            fcalc = self.get_fcalc()
        dtype, est, sub, idx = ctx.F_obs.dtype, ctx.est, ctx.sub, scaler.twin_index
        A_full = scaler.untwinned(fcalc).abs().to(dtype) * est.alpha.to(dtype)
        eps = est.epsilon.to(dtype) if est.epsilon is not None else None
        S_full = complex_var_from_beta(self._model_error(est).to(dtype), eps)
        return _TwinLossInputs(
            **{f: getattr(ctx, f) for f in SigmaALossInputs.__dataclass_fields__},
            A_own=sub.select(A_full),
            A_mate=sub.select(A_full[idx]),
            S_mate=sub.select(S_full[idx]),
            centric_mate=sub.select(self._data.centric[idx]),
            a=scaler.twin_fraction,
        )

    def _per_refl(self, ctx: _TwinLossInputs) -> torch.Tensor:
        """``ml_i``'s likelihood at the moment-matched centre and variance."""
        A, S = twin_moment_match(
            ctx.A_own, ctx.A_mate, ctx.Sigma, ctx.S_mate,
            ctx.centric, ctx.centric_mate, ctx.a,
        )
        return super()._per_refl(replace(ctx, F_calc=A, Sigma=S))
