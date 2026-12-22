"""``--xray-mode ml_i``: the intensity ML target, marginalising the intensity error."""

from dataclasses import replace

import torch

from torchref.base.targets.xray_ml_intensity import ml_intensity_nll_per_refl
from torchref.refinement.model_error_estimation.sigma_a import TwinMates
from torchref.scaling.twin import TwinScaler

from .ml_full import MLFullXrayTarget
from .observable import IntensityObservableMixin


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


class MLIntensityTwinXrayTarget(MLIntensityXrayTarget):
    """``ml_i`` for a two-domain twin: the twinned true intensity, moment-matched.

    The observed intensity is ``(1 - a) J1 + a J2 +`` measurement error, with ``J1`` and
    ``J2`` the error-free intensities of the two domains, each Rice about
    ``alpha |F_calc|`` at its own reflection (``h`` and ``T h``) and independent given
    the model. :func:`~torchref.base.targets.xray_ml_intensity.twin_moment_match`
    replaces the mixture by the one Rice with its mean and variance, and the ``ml_i``
    likelihood is evaluated on that, at ``ml_i``'s cost. Exact at ``a = 0``.

    ``alpha`` and ``beta_model`` are the shared estimator's, fitted per domain through
    the same moment match; see
    :class:`~torchref.refinement.model_error_estimation.sigma_a.TwinMates`.

    Raises
    ------
    TypeError
        At the first evaluation, if the scaler is not a
        :class:`~torchref.scaling.twin.TwinScaler`.
    """

    supports_twinning = True

    def _twin_mates(self, fcalc) -> TwinMates:
        """Each reflection's untwinned amplitudes at ``h`` and ``T h``."""
        scaler = self._scaler
        if not isinstance(scaler, TwinScaler):
            raise TypeError(
                f"{type(self).__name__} needs a TwinScaler (set a twin law), got "
                f"{type(scaler).__name__}; use 'ml_i' for untwinned data"
            )
        F = scaler.untwinned(self.get_fcalc() if fcalc is None else fcalc).abs()
        return TwinMates.from_index(
            F,
            self._data.centric,
            self._geom()[0].to(F.dtype),
            scaler.twin_index,
            scaler.twin_fraction,
        )

    def _per_refl(self, ctx) -> torch.Tensor:
        """``ml_i``'s likelihood at the moment-matched centre and variance."""
        est, dtype, index = ctx.est, ctx.F_calc.dtype, self._scaler.twin_index
        A, S = ctx.twin.map(ctx.sub.select).match(
            ctx.compact(est.alpha),
            ctx.compact(est.beta_model),
            ctx.compact(est.epsilon),
            ctx.centric,
            mate=(ctx.compact(est.alpha[index]), ctx.compact(est.beta_model[index])),
        )
        return super()._per_refl(replace(ctx, F_calc=A.to(dtype), Sigma=S.to(dtype)))
