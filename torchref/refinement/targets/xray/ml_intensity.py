"""``--xray-mode ml_i``: the intensity ML target, marginalising the intensity error."""

import torch

from torchref.base.targets.xray_ml_intensity import ml_intensity_nll_per_refl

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
