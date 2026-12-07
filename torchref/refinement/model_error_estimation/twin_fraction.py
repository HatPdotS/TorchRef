"""Twin-fraction estimation from absolute intensities, robust to model error.

The twin fraction ``a`` of a two-domain twin enters the predicted intensity as
``P_a I_c = (1 - a) I_c(h) + a I_c(T h)`` (:func:`~torchref.base.reciprocal.twinning.twin_mix`).
Fitting ``a`` by putting ``P_a I_c`` straight into a least-squares or Gaussian target is
**biased toward 0.5** whenever the model is imperfect: ``I_c(h)`` and ``I_c(T h)`` carry
independent errors, the mixture averages them, and so a larger ``a`` shrinks the
predicted contrast toward what an attenuated, partly wrong model should predict. With a
model whose prediction must be attenuated by ``D`` to match the data (``D`` the
regression slope of the truth on the model), the constrained fit returns about
``a0 D + (1 - D) / 2`` instead of ``a0``. The same happens to a fit against a light-minus-
dark *difference*, where ``D`` is far below 1 because the model difference is the least
accurate part of the model.

This module estimates ``a`` the way the sigma_A-family targets treat model error: the
expected observation given the model is ``k_s P_a I_c + c_s`` per resolution shell ``s``,
with a free slope (the ``D**2``-like attenuation together with the scale) and a free
intercept (the ``eps * sigma_Delta**2`` power the model does not explain). Both are
profiled out in closed form, and so is a residual variance per shell, leaving a
one-dimensional Gaussian profile likelihood in ``a`` that is evaluated exactly on a grid
and refined by a parabola. The per-shell variance matters on real data: the lowest shell
holds the strongest reflections and the largest solvent and scale errors, and those are
the same for ``h`` and ``T h``. Pooled into one variance they dominate the fit, which
then reads them as anti-twinning. The slope and
intercept absorb what ``a`` otherwise would; what is left to ``a`` is the one thing they
cannot mimic, the exchange of intensity between ``h`` and ``T h``.

Use absolute intensities (every dataset of a collection can be pooled, each with its own
shell coefficients), not differences: they carry by far the most information on ``a``.
"""

from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from torchref.config import get_int_dtype

__all__ = ["TwinFractionEstimate", "estimate_twin_fraction"]


@dataclass
class TwinFractionEstimate:
    """Result of :func:`estimate_twin_fraction`.

    Attributes
    ----------
    twin_fraction : float
        The estimate, in ``[0, 0.5]``.
    stderr : float
        Standard error from the curvature of the profile likelihood; NaN when the
        minimum is on the edge of the grid. Indicative only: errors of twin mates and of
        neighbouring reflections are not independent.
    grid : torch.Tensor
        ``(n_grid,)`` fractions the profile was evaluated at.
    profile : torch.Tensor
        ``(n_grid,)`` ``sum_s n_s log RSS_s(a)``, twice the negative log-likelihood up
        to a constant, after profiling out the shell coefficients and variances. Its
        minimum is the estimate.
    n_reflections : int
        Observations used (summed over datasets).
    alternative_setting : bool
        The data fit ``1 - a`` far better than ``a``: they are indexed in the other
        setting of the twin law relative to the model, and ``twin_fraction`` (then near
        0.5) is meaningless. Reindex the data with the twin law before refining.
    shell_fractions : torch.Tensor or None
        ``(n_datasets * n_shells,)`` the minimum of each shell's own profile, shells in
        order of increasing resolution within each dataset. A steady rise with
        resolution means the twin mates' true intensities are correlated (NCS close to
        the twin axis) and the poorer high-resolution model mistakes that for twinning:
        the overall estimate is then high, and the low-resolution shells are closer to
        the truth.
    """

    twin_fraction: float
    stderr: float
    grid: torch.Tensor
    profile: torch.Tensor
    n_reflections: int
    alternative_setting: bool = False
    shell_fractions: Optional[torch.Tensor] = None


def _shell_of(
    d_star_sq: torch.Tensor, mask: torch.Tensor, n_shells: int
) -> torch.Tensor:
    """Equal-count shell label per reflection, counted over the reflections in ``mask``."""
    used = d_star_sq[mask]
    n_shells = max(1, min(n_shells, int(used.numel()) // 50))
    qs = torch.linspace(
        0, 1, n_shells + 1, dtype=d_star_sq.dtype, device=d_star_sq.device
    )
    edges = torch.quantile(used, qs[1:-1])
    return torch.bucketize(d_star_sq, edges).to(get_int_dtype())


def estimate_twin_fraction(
    I_obs: torch.Tensor,
    I_calc: torch.Tensor,
    twin_index: torch.Tensor,
    mask: torch.Tensor,
    d_star_sq: torch.Tensor,
    *,
    sigma: Optional[torch.Tensor] = None,
    n_shells: int = 10,
    n_grid: int = 501,
    fractions: Optional[Sequence[float]] = None,
) -> TwinFractionEstimate:
    """Estimate the twin fraction from observed and calculated intensities.

    Minimises, over ``a``,

        sum_d sum_s n_s log min_{k, c} sum_{h in s} w (I_obs - k P_a I_calc - c)**2,

    with separately profiled slope ``k``, intercept ``c`` and residual variance for every
    dataset ``d`` and resolution shell ``s`` of ``n_s`` reflections. See the module docstring for why the free slope and intercept
    remove the bias of a direct fit.

    The weights ``w`` are uniform within a shell by default. That is deliberate:
    ``sigma(I)`` grows with the *true* intensity, so under model error ``1/sigma**2``
    weights are correlated with the residual and pull the estimate toward 0.5 again
    (by +0.06 at ``a = 0.2`` for a model at ``sigma_A = 0.9`` in a Wilson simulation).
    Uniform weights cost some efficiency and keep the estimate consistent.

    Parameters
    ----------
    I_obs : torch.Tensor
        ``(n_datasets, N)`` or ``(N,)`` observed (twinned) intensities.
    I_calc : torch.Tensor
        Same shape, **untwinned** model intensities ``|F_calc|**2`` on the same rows,
        any overall scale. Detached internally: this is an estimate, not a loss.
    twin_index : torch.Tensor
        ``(N,)`` mate rows, :attr:`~torchref.base.reciprocal.twinning.TwinIndex.index`.
    mask : torch.Tensor
        Bool, ``(N,)`` or the shape of ``I_obs``: reflections to use. Exclude those
        whose mate is missing (``~TwinIndex.found``) and the free set; self-mapped
        reflections may stay (they carry no information on ``a`` but help fix ``k, c``).
    d_star_sq : torch.Tensor
        ``(N,)`` ``1/d**2`` in Å⁻², for the resolution shells.
    sigma : torch.Tensor, optional
        Same shape as ``I_obs``. Given, ``w = 1/sigma**2``; only safe when the model
        error is negligible against the measurement error (see above). Default None,
        uniform weights.
    n_shells : int, optional
        Equal-count shells per dataset. Default 10; reduced so every shell keeps at
        least 50 reflections.
    n_grid : int, optional
        Grid points on ``[0, 0.5]``. Default 501 (step 0.001), refined by a parabola.
    fractions : sequence of float, optional
        Evaluate on these fractions instead of the uniform grid.

    Returns
    -------
    TwinFractionEstimate

    Notes
    -----
    Per-shell sums are taken after centring every quantity on its weighted shell mean
    and scaling by the shell's mean observed intensity, so the profile is accurate in
    float32. Costs one GPU→CPU sync.
    """
    I_obs = torch.atleast_2d(I_obs.detach())
    if sigma is None:
        sigma = torch.ones_like(I_obs)
    sigma = torch.atleast_2d(sigma.detach()).to(I_obs.dtype)
    I_calc = torch.atleast_2d(I_calc.detach()).to(I_obs.dtype)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0).expand_as(I_obs)
    mask = mask & torch.isfinite(I_obs) & torch.isfinite(sigma) & (sigma > 0)
    mask = mask & torch.isfinite(I_calc)
    dt, dev = I_obs.dtype, I_obs.device
    if fractions is None:
        grid = torch.linspace(0.0, 0.5, n_grid, dtype=dt, device=dev)
    else:
        grid = torch.as_tensor(list(fractions), dtype=dt, device=dev)

    d_star_sq = d_star_sq.to(dt)
    num_terms = []  # per group: (Sxy, Sdy, Sxx, Sxd, Sdd, Syy)
    n_used = 0
    for j in range(I_obs.shape[0]):
        m = mask[j]
        shell = _shell_of(d_star_sq, m, n_shells)
        n_groups = int(shell.max()) + 1
        x = I_calc[j]
        dx = x[twin_index] - x
        y = I_obs[j]
        w = torch.where(m, 1.0 / sigma[j].clamp(min=1e-30) ** 2, torch.zeros_like(y))
        y = torch.where(m, y, torch.zeros_like(y))
        x = torch.where(m, x, torch.zeros_like(x))
        dx = torch.where(m, dx, torch.zeros_like(dx))

        def gsum(v, shell=shell, n_groups=n_groups):
            return torch.zeros(n_groups, dtype=dt, device=dev).index_add_(0, shell, v)

        # Normalise each shell by its mean observed intensity so the sums below stay
        # O(1); then centre on the weighted shell means, which is the intercept profiled
        # out, and keeps the large-minus-large cancellation out of float32.
        ref = (
            gsum(torch.where(m, I_obs[j].abs(), torch.zeros_like(y)))
            / gsum(m.to(dt)).clamp(min=1.0)
        ).clamp(min=1e-30)
        r = ref[shell]
        y, x, dx = y / r, x / r, dx / r
        # Rescaling the weights by r**2 alongside leaves every residual term, and hence
        # the profile, exactly as it was.
        w = w * r**2
        sw = gsum(w).clamp(min=1e-30)
        ym, xm, dm = (gsum(w * v) / sw for v in (y, x, dx))
        yc, xc, dc = y - ym[shell], x - xm[shell], dx - dm[shell]
        num_terms.append(
            torch.stack(
                [
                    gsum(w * xc * yc),
                    gsum(w * dc * yc),
                    gsum(w * xc * xc),
                    gsum(w * xc * dc),
                    gsum(w * dc * dc),
                    gsum(w * yc * yc),
                    gsum(m.to(dt)),
                ]
            )
        )
        n_used += int(m.sum())
    S = torch.cat(num_terms, dim=1)  # (7, n_groups_total)
    Sxy, Sdy, Sxx, Sxd, Sdd, Syy, n_g = S

    def shell_profiles(fr: torch.Tensor) -> torch.Tensor:
        a = fr.unsqueeze(1)
        num = (Sxy + a * Sdy) ** 2
        den = (Sxx + 2 * a * Sxd + a * a * Sdd).clamp(min=1e-30)
        rss = (Syy - num / den).clamp(min=1e-30)
        # Every shell has its own residual variance, profiled out: a poorly modelled
        # shell counts for its reflections, not for the size of its residuals. Without
        # this the lowest shell dominates, and its solvent and scale errors are the same
        # for h and T h, which the fit reads as anti-twinning.
        return n_g * torch.log(rss)

    def profile_at(fr: torch.Tensor) -> torch.Tensor:
        return shell_profiles(fr).sum(dim=1)

    per_shell = shell_profiles(grid)
    profile = per_shell.sum(dim=1)
    shell_fractions = grid[per_shell.argmin(dim=0)]
    # Data indexed throughout in the other setting look like a ~ 1, which the [0, 0.5]
    # grid folds onto 0.5. The mirrored grid tells the two apart; 9 = a 3-sigma
    # likelihood-ratio margin.
    mirrored = profile_at(1.0 - grid)
    alternative_setting = bool(float(mirrored.min()) < float(profile.min()) - 9.0)

    i = int(torch.argmin(profile))
    a_hat = float(grid[i])
    stderr = float("nan")
    if 0 < i < len(grid) - 1:
        y0, y1, y2 = (float(profile[k]) for k in (i - 1, i, i + 1))
        h0, h1 = float(grid[i] - grid[i - 1]), float(grid[i + 1] - grid[i])
        # float32 grid spacing varies by ~1e-5 relative; only a truly uneven grid fails.
        if abs(h0 - h1) < 1e-3 * max(h0, h1):
            curv = (y0 - 2 * y1 + y2) / h0**2
            if curv > 0:
                a_hat = float(grid[i]) + 0.5 * h0 * (y0 - y2) / (y0 - 2 * y1 + y2)
                # profile = 2 * (negative log-likelihood) up to a constant.
                stderr = (2.0 / curv) ** 0.5
    return TwinFractionEstimate(
        twin_fraction=min(max(a_hat, 0.0), 0.5),
        stderr=stderr,
        grid=grid,
        profile=profile,
        n_reflections=n_used,
        alternative_setting=alternative_setting,
        shell_fractions=shell_fractions,
    )
