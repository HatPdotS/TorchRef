"""Twin-fraction estimation from absolute intensities, robust to model error.

The twin fraction ``a`` enters the prediction as ``(1 - a) I_c(h) + a I_c(T h)``
(:func:`~torchref.base.reciprocal.twinning.twin_mix`). Fitting ``a`` through a target
that has no model-error term is biased toward 0.5: ``I_c(h)`` and ``I_c(T h)`` carry
independent errors, the mixture averages them, and a larger ``a`` shrinks the predicted
contrast to what an attenuated, partly wrong model should predict. Against a
light-minus-dark difference, the least accurate part of a model, the bias is worse.

Here the expected observation per resolution shell ``s`` is ``k_s P_a I_c + c_s``: a free
slope (scale and the ``D**2``-like attenuation) and a free intercept (the
``eps sigma_Delta**2`` power the model does not explain), both profiled out in closed
form together with a residual variance per shell. What is left to ``a`` is the one thing
they cannot mimic, the exchange of intensity between ``h`` and ``T h``.
"""

import logging
from dataclasses import dataclass

import torch

from torchref.config import get_int_dtype

__all__ = ["TwinFractionEstimate", "estimate_twin_fraction"]

log = logging.getLogger(__name__)


@dataclass
class TwinFractionEstimate:
    """Result of :func:`estimate_twin_fraction`.

    Attributes
    ----------
    twin_fraction : float
        The estimate, in ``[0, 0.5]``.
    stderr : float
        From the curvature of the profile likelihood; NaN when the minimum is on the
        edge of the grid. Indicative only: errors of twin mates and of neighbouring
        reflections are not independent.
    n_reflections : int
        Observations used, summed over datasets.
    alternative_setting : bool
        The data fit ``1 - a`` far better than ``a``: they are indexed in the twin law's
        other setting relative to the model, and ``twin_fraction`` is meaningless.
        Reindex the data with the twin law.
    """

    twin_fraction: float
    stderr: float
    n_reflections: int
    alternative_setting: bool = False


def _shell_sums(
    I_obs: torch.Tensor,
    I_calc: torch.Tensor,
    twin_index: torch.Tensor,
    mask: torch.Tensor,
    d_star_sq: torch.Tensor,
    n_shells: int,
) -> torch.Tensor:
    """Centred second moments of one dataset per equal-count shell, ``(7, n_shells)``."""
    dt = I_obs.dtype
    n_shells = max(1, min(n_shells, int(mask.sum()) // 50))
    qs = torch.linspace(0, 1, n_shells + 1, dtype=dt, device=I_obs.device)
    shell = torch.bucketize(d_star_sq, torch.quantile(d_star_sq[mask], qs[1:-1]))
    shell = shell.to(get_int_dtype())

    def gsum(v):
        return torch.zeros(n_shells, dtype=dt, device=I_obs.device).index_add_(
            0, shell, torch.where(mask, v, torch.zeros_like(v))
        )

    n = gsum(torch.ones_like(I_obs))
    # Divide by the shell's mean |I_obs| so the sums are O(1), then centre on the shell
    # means (the profiled intercept): keeps the large-minus-large cancellation out of
    # float32. Neither changes the profile.
    r = (gsum(I_obs.abs()) / n.clamp(min=1.0)).clamp(min=1e-30)[shell]
    y, x = I_obs / r, I_calc / r
    dx = (I_calc[twin_index] - I_calc) / r
    yc, xc, dc = (v - (gsum(v) / n.clamp(min=1.0))[shell] for v in (y, x, dx))
    return torch.stack(
        [gsum(xc * yc), gsum(dc * yc), gsum(xc * xc), gsum(xc * dc), gsum(dc * dc)]
        + [gsum(yc * yc), n]
    )


def estimate_twin_fraction(
    I_obs: torch.Tensor,
    I_calc: torch.Tensor,
    twin_index: torch.Tensor,
    mask: torch.Tensor,
    d_star_sq: torch.Tensor,
    *,
    n_shells: int = 10,
    n_grid: int = 501,
) -> TwinFractionEstimate:
    """Estimate the twin fraction from observed and calculated intensities.

    Minimises over ``a``

        sum_d sum_s n_s log min_{k, c} sum_{h in s} (I_obs - k P_a I_calc - c)**2,

    with slope ``k``, intercept ``c`` and residual variance profiled separately for every
    dataset ``d`` and resolution shell ``s`` of ``n_s`` reflections. The weights are
    uniform: ``sigma(I)`` grows with the true intensity, so under model error
    ``1/sigma**2`` weights correlate with the residual and pull the estimate toward 0.5.
    A residual variance per shell keeps the lowest shell, whose solvent and scale errors
    are shared by ``h`` and ``T h``, from dominating and reading as anti-twinning.

    Parameters
    ----------
    I_obs : torch.Tensor
        ``(n_datasets, N)`` or ``(N,)`` observed (twinned) intensities.
    I_calc : torch.Tensor
        Same shape, **untwinned** model intensities ``|F_calc|**2`` on the same rows, any
        overall scale. Detached: this is an estimate, not a loss.
    twin_index : torch.Tensor
        ``(N,)`` mate rows, :attr:`~torchref.base.reciprocal.twinning.TwinIndex.index`.
    mask : torch.Tensor
        Bool, ``(N,)`` or the shape of ``I_obs``: reflections to use. Exclude those whose
        mate is missing (``~TwinIndex.found``) and the free set.
    d_star_sq : torch.Tensor
        ``(N,)`` ``1/d**2`` in Å⁻², for the resolution shells.
    n_shells : int, optional
        Equal-count shells per dataset, reduced so each keeps at least 50 reflections.
    n_grid : int, optional
        Grid points on ``[0, 0.5]``; the minimum is refined by a parabola.

    Returns
    -------
    TwinFractionEstimate
        Logs a warning when the data are indexed in the law's other setting.

    Notes
    -----
    Costs one GPU→CPU sync.
    """
    I_obs = torch.atleast_2d(I_obs.detach())
    I_calc = torch.atleast_2d(I_calc.detach()).to(I_obs.dtype)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0).expand_as(I_obs)
    mask = mask & torch.isfinite(I_obs) & torch.isfinite(I_calc)
    d_star_sq = d_star_sq.to(I_obs.dtype)
    Sxy, Sdy, Sxx, Sxd, Sdd, Syy, n_s = torch.cat(
        [
            _shell_sums(I_obs[j], I_calc[j], twin_index, mask[j], d_star_sq, n_shells)
            for j in range(len(I_obs))
        ],
        dim=1,
    )

    def profile(fr: torch.Tensor) -> torch.Tensor:
        a = fr.unsqueeze(1)
        den = (Sxx + 2 * a * Sxd + a * a * Sdd).clamp(min=1e-30)
        rss = (Syy - (Sxy + a * Sdy) ** 2 / den).clamp(min=1e-30)
        return (n_s * torch.log(rss)).sum(dim=1)

    grid = torch.linspace(0.0, 0.5, n_grid, dtype=I_obs.dtype, device=I_obs.device)
    prof = profile(grid)
    # Data indexed in the other setting look like a ~ 1, which [0, 0.5] folds onto
    # 0.5; the mirrored grid tells the two apart. 9 is a 3-sigma likelihood-ratio margin.
    alternative = bool(float(profile(1.0 - grid).min()) < float(prof.min()) - 9.0)
    if alternative:
        log.warning(
            "Twin fraction: the data fit the twin law's other indexing setting far "
            "better. Reindex the reflections with the twin law; the fraction is "
            "meaningless."
        )

    i = int(torch.argmin(prof))
    a_hat, stderr = float(grid[i]), float("nan")
    if 0 < i < n_grid - 1:
        y0, y1, y2 = (float(prof[k]) for k in (i - 1, i, i + 1))
        h = 0.5 / (n_grid - 1)
        curv = (y0 - 2 * y1 + y2) / h**2
        if curv > 0:
            a_hat += 0.5 * h * (y0 - y2) / (y0 - 2 * y1 + y2)
            # The profile is twice the negative log-likelihood up to a constant.
            stderr = (2.0 / curv) ** 0.5
    return TwinFractionEstimate(
        twin_fraction=min(max(a_hat, 0.0), 0.5),
        stderr=stderr,
        n_reflections=int(mask.sum()),
        alternative_setting=alternative,
    )
