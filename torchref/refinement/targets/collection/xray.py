"""Collection (multi-dataset) X-ray targets.

One X-ray likelihood across a paired ``DatasetCollection`` + ``ModelCollection``, keys
matched so each timepoint dataset meets its own mixed model:

:class:`CollectionDifferenceTarget`
    Mean-based differences on amplitudes; the primary optimization driver.
:class:`CollectionDifferenceIntensityTarget`
    The same on intensities -- the whole class is one ``observable`` declaration.
:class:`CollectionDifferenceSigmaDTarget`
    The amplitude difference centred on ``alpha * dF_calc`` with the unexplained
    difference power ``beta_model`` added to the measurement variance, both from one
    shell-free fit on the free set.
:class:`CollectionMLTarget`
    Read MLF per dataset at one shared Luzzati ``beta``, pooled over every dataset's free
    reflections and owned by the target rather than the scaler. The absolute channel.

All of them get their observations, model, mask and likelihood seam from
:class:`~torchref.refinement.targets.collection.base.CollectionXrayTarget`, so each row is
a ``_per_refl`` and nothing else. The selectable set is
:data:`~torchref.refinement.targets.collection._specs.COLLECTION_XRAY_TARGETS`.

"""

from typing import TYPE_CHECKING, Dict

import torch

from torchref.base.reciprocal import get_scattering_vectors
from torchref.base.reciprocal.twinning import twin_mix
from torchref.base.targets.xray_likelihoods import (
    complex_var_from_beta,
    gaussian_per_refl,
    rice_per_refl,
)
from torchref.config import get_int_dtype
from torchref.refinement.model_error_estimation.difference_power import (
    DifferencePowerConfig,
    DifferencePowerEstimator,
)
from torchref.refinement.model_error_estimation.sigma_a import (
    SigmaAEstimator,
    epsilon_from_hkl,
)
from torchref.utils.stats import (
    VERBOSITY_DETAILED,
    VERBOSITY_STANDARD,
    StatEntry,
    stat,
)

from ._util import common_geom
from .base import (
    CollectionSigmaALossInputs,
    CollectionSigmaDLossInputs,
    CollectionXrayTarget,
)

if TYPE_CHECKING:
    from torchref.io.datasets.collection import DatasetCollection
    from torchref.model.model_collection import ModelCollection
    from torchref.scaling.scaler_base import ScalerBase


# =========================================================================
# CollectionDifferenceTarget
# =========================================================================


class CollectionDifferenceTarget(CollectionXrayTarget):
    """
    Mean-based difference target over a DatasetCollection + ModelCollection.

    Differences are taken against the **mean** of all N datasets (dark +
    timepoints), with the error propagation that the dataset/mean covariance
    demands::

        F_mean(h) = (1/N) Σ_i F_obs_i(h)
        ΔF_obs_i  = F_obs_i - F_mean
        ΔF_calc_i = |F_calc_i| - F_calc_mean

        Var(F_i - F_mean) = σ_i²·(1 - 2/N) + (Σ_j σ_j²)/N²

    At N=2 both rows carry the same term, so loss and gradient are twice those of direct
    dark-reference subtraction (the loss plus a constant); above that the mean reference
    is the quieter one.

    A reflection counts only if it is in this target's subset in **every** dataset.

    Parameters
    ----------
    dataset_collection : DatasetCollection
    model_collection : ModelCollection
    scaler : ScalerBase
        Single scaler applied to all F_calc (uses ``forward_mixed``
        with per-model fractions when available).
    use_work_set : bool
        Legacy bool; superseded by ``use_set``. If True, loss on the work set.
    use_set : str, optional
        Canonical 3-way subset selector ``"work"``/``"free"``/``"val"``.
    """

    name: str = "difference_xray"

    #: There is no difference from a single dataset.
    min_datasets: int = 2

    def __init__(
        self,
        dataset_collection: "DatasetCollection",
        model_collection: "ModelCollection",
        scaler: "ScalerBase" = None,
        use_work_set: bool = True,
        use_set: str = None,
    ):
        super().__init__(
            dataset_collection,
            model_collection,
            scaler=scaler,
            use_work_set=use_work_set,
            use_set=use_set,
        )

    def _loss_inputs(self, recalc: bool = False):
        """The base's stack, with the mask narrowed across datasets.

        A reflection counts only if it is in this target's subset in **every** dataset:
        the per-reflection mean ties them together, so a reflection missing from one
        member would silently shift the reference for all the others. Narrowed here
        rather than inside ``_per_refl`` so ``forward``'s sum and ``residuals``'
        array agree on which reflections count.
        """
        ctx = super()._loss_inputs(recalc=recalc)
        mask_all = ctx.mask.all(dim=0, keepdim=True).expand_as(ctx.mask)
        return ctx._replace(mask=mask_all)

    def _per_refl(self, ctx) -> torch.Tensor:
        """Gaussian NLL of the difference-from-mean, per reflection and unreduced."""
        N = len(ctx.keys)
        mask_all = ctx.mask[0]  # (n_hkl,) -- every row is the same after _loss_inputs

        delta_obs = ctx.obs - ctx.obs.mean(dim=0)
        delta_calc = ctx.model - ctx.model.mean(dim=0)

        # Var(F_i - F_mean) = sigma_i^2 (1 - 2/N) + (sum_j sigma_j^2) / N^2
        sum_sigma_sq = (ctx.sigma**2).sum(dim=0)
        sigma_diff_sq = ctx.sigma**2 * (1 - 2.0 / N) + sum_sigma_sq / (N**2)
        sigma_diff = torch.sqrt(sigma_diff_sq.clamp(min=1e-12))

        # Mask via torch.where, not boolean indexing: no nonzero() device sync.
        delta_obs = torch.where(mask_all, delta_obs, torch.zeros_like(delta_obs))
        delta_calc = torch.where(mask_all, delta_calc, torch.zeros_like(delta_calc))
        sigma_diff = torch.where(mask_all, sigma_diff, torch.ones_like(sigma_diff))

        # Floored on the PROPAGATED difference sigma, not the raw measurement sigma --
        # that is the quantity dividing the residual here.
        sigma_safe = sigma_diff.clamp(min=self._sigma_floor(sigma_diff, ctx.mask))

        nll = gaussian_per_refl(delta_obs, delta_calc, sigma_safe**2, var_floor=0.0)
        # A single NaN would poison the whole gradient; 1e6 lets the step be rejected.
        return torch.where(torch.isfinite(nll), nll, torch.full_like(nll, 1e6))


class CollectionDifferenceIntensityTarget(CollectionDifferenceTarget):
    """The difference-from-mean target on **intensities** instead of amplitudes.

    A one-line row: the base reads ``I``/``sigI`` and predicts ``|F_calc|**2``, and the
    difference-from-mean algebra is observable-agnostic --
    ``Var(x_i - x_mean) = sigma_i^2 (1 - 2/N) + (sum_j sigma_j^2)/N^2`` holds for any
    quantity whose members share a mean. So the whole row is the ``observable``
    declaration, which is the point of having the axis at all.

    Prefer it over :class:`CollectionDifferenceTarget` when the difference signal is weak
    relative to the measurement error, because ``F_obs`` on a merged dataset is a
    French-Wilson posterior: strictly positive, so it reshapes exactly the weak reflections
    a small difference lives in, and it cannot represent a negative intensity at all.
    Prefer the amplitude row when the output difference *map* is the product, since the DED
    coefficients are amplitudes and keeping the loss and the map in one space is one fewer
    conversion to get wrong.

    Both rows are offered rather than one chosen: which wins is a property of a dataset's
    signal-to-noise, not something to settle once in the library.
    """

    name: str = "difference_intensity_xray"
    observable: str = "intensity"


# =========================================================================
# CollectionTwinnedDifferenceIntensityTarget
# =========================================================================


class CollectionTwinnedDifferenceIntensityTarget(CollectionDifferenceIntensityTarget):
    """The intensity difference target with the **model** twinned before comparison.

    The data are left untouched. Detwinning the observations would amplify their noise
    by ``sqrt((1-a)**2 + a**2) / (1-2a)`` and correlate the errors of twin mates, so the
    prediction is mixed the way the measurement was::

        I_model(h) <- (1 - a) I_model(h) + a I_model(T h)

    **The order of the two mixtures matters.** A timepoint's model is already a coherent
    mixture of the dark and light states at occupancy ``q`` (one unit cell and phase
    origin, so structure factors add), which ``ModelCollection`` has applied by the time
    this target sees anything. Twinning is incoherent (separate domains add as
    intensities), so the chain is amplitude mixture, square, twin mixture. That is what
    taking the parent's intensity and applying
    :func:`~torchref.base.reciprocal.twinning.twin_mix` does.

    A self-mapped reflection gathers its own value, so twinning is the identity on it.
    Reflections whose mate was not measured cannot be predicted and are masked.

    Parameters
    ----------
    dataset_collection, model_collection, scaler, use_work_set, use_set
        As for :class:`CollectionDifferenceIntensityTarget`.
    twin_index : torch.Tensor
        ``(n_hkl,)`` mate rows on the collection's shared ASU list, from
        :func:`~torchref.base.reciprocal.twinning.build_twin_index`.
    twin_found : torch.Tensor, optional
        ``(n_hkl,)`` bool, mate measured. Default: all True.
    twin_fraction : float, optional
        ``a`` in ``[0, 0.5]``. Default 0, which reproduces the untwinned row exactly.

    Notes
    -----
    The fraction is a plain float, never an optimiser parameter. Fitted through this
    target it is biased toward 0.5: a difference model's errors at ``h`` and ``T h`` are
    independent, and mixing them always lowers the misfit. Estimate it from absolute
    intensities with
    :func:`~torchref.refinement.model_error_estimation.twin_fraction.estimate_twin_fraction`
    and pass the result to :meth:`set_twin_fraction`. ``torchref.difference-refine
    --refine-twin-fraction`` does exactly that.

    It lives on the target rather than on
    :class:`~torchref.model.model_collection.ModelCollection` because it describes the
    crystal and the measurement, not the dark/light populations. Despite the name,
    ``lambda_twin`` (activation dispersion) has nothing to do with it.
    """

    name: str = "difference_twin_intensity_xray"
    observable: str = "intensity"

    def __init__(
        self,
        dataset_collection: "DatasetCollection",
        model_collection: "ModelCollection",
        scaler: "ScalerBase" = None,
        use_work_set: bool = True,
        use_set: str = None,
        *,
        twin_index: torch.Tensor = None,
        twin_found: torch.Tensor = None,
        twin_fraction: float = 0.0,
    ):
        super().__init__(
            dataset_collection,
            model_collection,
            scaler=scaler,
            use_work_set=use_work_set,
            use_set=use_set,
        )
        if twin_index is None:
            raise ValueError(
                "twin_index is required; build it with "
                "torchref.base.reciprocal.twinning.build_twin_index on the collection's hkl"
            )
        n_hkl = len(dataset_collection.hkl)
        if len(twin_index) != n_hkl:
            raise ValueError(
                f"twin_index has {len(twin_index)} entries but the collection carries "
                f"{n_hkl} reflections"
            )
        dev = dataset_collection.hkl.device
        if twin_found is None:
            twin_found = torch.ones(n_hkl, dtype=torch.bool, device=dev)
        self.register_buffer("_twin_index", twin_index.to(get_int_dtype()).to(dev))
        self.register_buffer("_twin_found", twin_found.to(torch.bool).to(dev))
        self._twin_fraction = 0.0
        self.set_twin_fraction(twin_fraction)

    @property
    def twin_fraction(self) -> float:
        """The twin fraction ``a`` in use."""
        return self._twin_fraction

    def set_twin_fraction(
        self, value: float
    ) -> "CollectionTwinnedDifferenceIntensityTarget":
        """Set ``a``; it must lie in ``[0, 0.5]``."""
        if not 0.0 <= float(value) <= 0.5:
            raise ValueError(f"twin_fraction must lie in [0, 0.5], got {value}")
        self._twin_fraction = float(value)
        return self

    def estimate_twin_fraction(self, apply: bool = True):
        """Estimate ``a`` from the absolute intensities of every dataset this row fits.

        Pools the observed intensities of the dark and every timepoint dataset against
        their own untwinned model intensities, with free per-shell slopes and intercepts
        per dataset; see
        :func:`~torchref.refinement.model_error_estimation.twin_fraction.estimate_twin_fraction`
        for why this, and not the gradient of this difference target, is unbiased.
        Uses this row's subset (the work set by default) and its twin-mate mask.

        Parameters
        ----------
        apply : bool, optional
            Also set the estimate as this target's fraction. Default True.

        Returns
        -------
        TwinFractionEstimate
        """
        from torchref.refinement.model_error_estimation.twin_fraction import (
            estimate_twin_fraction,
        )

        dc = self._dataset_collection
        keys = self._keys()
        with torch.no_grad():
            self._reset_model_caches()
            obs, _ = self._stack_observations(keys)
            I_calc = super()._stack_model(keys, recalc=True)
            mask = dc.stack_masks(keys, use_set=self.use_set)
            mask = mask & self._twin_found.unsqueeze(0) & torch.isfinite(obs)
            cell = dc[keys[0]].cell
            dss = (torch.norm(get_scattering_vectors(dc.hkl, cell), dim=1) ** 2).to(
                I_calc.dtype
            )
            est = estimate_twin_fraction(
                obs.to(I_calc.dtype), I_calc, self._twin_index, mask, dss
            )
        self._reset_model_caches()
        if apply:
            self.set_twin_fraction(est.twin_fraction)
        return est

    def _stack_model(self, keys, recalc: bool = False) -> torch.Tensor:
        """The parent's intensity, twin-mixed."""
        intensity = super()._stack_model(keys, recalc=recalc)
        return twin_mix(intensity, self._twin_index, self._twin_fraction)

    def _loss_inputs(self, recalc: bool = False):
        """The parent's mask, narrowed to reflections whose twin mate was measured."""
        ctx = super()._loss_inputs(recalc=recalc)
        mask = ctx.mask & self._twin_found.unsqueeze(0)
        return ctx._replace(mask=mask.all(dim=0, keepdim=True).expand_as(mask))

    def _rfactor_amp(self, data, model) -> torch.Tensor:
        """``sqrt((1-a) |Fc(h)|**2 + a |Fc(Th)|**2)``, the space the loss fits."""
        amp = super()._rfactor_amp(data, model)
        return torch.sqrt(twin_mix(amp**2, self._twin_index, self._twin_fraction))

    def stats(self) -> Dict[str, StatEntry]:
        """The parent's stats plus the twin fraction and the number of usable pairs."""
        out = super().stats()
        out["twin_fraction"] = stat(self._twin_fraction, VERBOSITY_STANDARD)
        out["twin_pairs_used"] = stat(int(self._twin_found.sum()), VERBOSITY_DETAILED)
        return out


# =========================================================================
# CollectionDifferenceSigmaDTarget
# =========================================================================


class CollectionDifferenceSigmaDTarget(CollectionDifferenceTarget):
    """The difference-from-mean Gaussian with a fitted model-error term.

    The parent compares ``dF_obs`` with ``dF_calc`` under the measurement variance
    alone. Here the likelihood is centred on ``alpha * dF_calc`` and its variance is
    ``beta_model + sigma_diff**2``: ``alpha`` is the Gaussian coupling of the model
    difference to the true one and ``beta_model`` the difference power the model does
    not explain. Both come from one
    :func:`~torchref.refinement.model_error_estimation.difference_power.
    fit_difference_power` on the pooled **free** reflections of the timepoint rows --
    ``alpha`` a smooth function of resolution, ``beta_model`` a smooth function of
    resolution times the dark-amplitude power law, no resolution shells. The reported
    sigmas are taken as calibrated (``k = 1``), as the likelihood itself uses them. A
    poor light model therefore inflates the variance where it fails instead of pulling
    the coordinates toward noise.

    At ``N = 2`` the timepoint row's difference from the mean is half the dark
    subtraction; ``beta_model`` and ``sigma_diff**2`` scale together and ``alpha`` is a
    ratio, so the fit is invariant to that factor. The fit is cached until
    :meth:`maintenance`, which ``LossState`` calls after each optimizer-step block.

    Parameters
    ----------
    difference_config : DifferencePowerConfig, optional
        Its ``gamma`` fixes the dark-amplitude exponent; fitted when omitted. Its
        ``sigma_scale`` is not used: the fit takes the reported sigmas as calibrated,
        as the likelihood itself does.
    """

    name: str = "difference_sigma_d_xray"

    def __init__(
        self,
        dataset_collection: "DatasetCollection",
        model_collection: "ModelCollection",
        scaler: "ScalerBase" = None,
        use_work_set: bool = True,
        use_set: str = None,
        difference_config: DifferencePowerConfig = None,
    ):
        super().__init__(
            dataset_collection,
            model_collection,
            scaler=scaler,
            use_work_set=use_work_set,
            use_set=use_set,
        )
        # Constructed once; the cached fit lives until maintenance() resets it.
        self._estimator = DifferencePowerEstimator(difference_config)
        self._eps_common: torch.Tensor = None
        self._dss_common: torch.Tensor = None
        self._centric_common: torch.Tensor = None
        self._geom_key: int = None

    def _common_geom(self):
        """``(epsilon, d_star_sq, centric)`` on the common HKL, cached per dark
        dataset."""
        data = self._dataset_collection[self._model_collection.dark_key]
        key = id(data)
        if self._eps_common is None or self._geom_key != key:
            self._eps_common, self._dss_common = common_geom(data)
            sg = getattr(data, "spacegroup", None)
            self._centric_common = sg.is_centric(data.hkl) if sg is not None else None
            self._geom_key = key
        return self._eps_common, self._dss_common, self._centric_common

    @staticmethod
    def _difference_terms(ctx):
        """Difference-from-mean observations, model and propagated sigma, ``(N, n_hkl)``."""
        N = len(ctx.keys)
        delta_obs = ctx.obs - ctx.obs.mean(dim=0)
        delta_calc = ctx.model - ctx.model.mean(dim=0)
        sum_sigma_sq = (ctx.sigma**2).sum(dim=0)
        sigma_diff_sq = ctx.sigma**2 * (1 - 2.0 / N) + sum_sigma_sq / (N**2)
        return delta_obs, delta_calc, torch.sqrt(sigma_diff_sq.clamp(min=1e-12))

    def _loss_inputs(self, recalc: bool = False):
        """The parent's stack plus ``alpha`` and ``beta_model`` on the common HKL.

        The fit sees the timepoint rows only (the dark row is the reference the
        differences are taken against), their free reflections present in every
        dataset, and a detached model difference, so gradients reach the models only
        through ``ctx.model``.
        """
        ctx = super()._loss_inputs(recalc=recalc)
        dark = ctx.keys.index(self._model_collection.dark_key)
        dtype = ctx.obs.dtype
        eps, dss, centric = self._common_geom()
        eps, dss = eps.to(dtype), dss.to(dtype)
        f_dark = ctx.obs[dark]
        fit = self._estimator.fit
        if fit is None:
            delta_obs, delta_calc, sigma_diff = self._difference_terms(ctx)
            rows = [i for i in range(len(ctx.keys)) if i != dark] or [dark]
            dc = self._dataset_collection
            n_rows = len(rows)
            # Each row's free set, independent of this target's own subset, narrowed to
            # reflections present in every member: where one is absent the stack holds
            # a finite placeholder (F = 0) that would enter the fit as a difference.
            present = torch.stack([dc[k].masks() for k in ctx.keys]).all(dim=0)
            fit_mask = torch.cat(
                [dc[ctx.keys[i]].free.mask & present for i in rows]
            ).to(ctx.mask.device)
            fit = self._estimator.get(
                torch.cat([delta_obs[i] for i in rows]),
                torch.cat([sigma_diff[i] for i in rows]),
                dss.repeat(n_rows),
                epsilon=eps.repeat(n_rows),
                f_dark=f_dark.repeat(n_rows),
                centric=centric.repeat(n_rows) if centric is not None else None,
                fit_mask=fit_mask,
                delta_calc=torch.cat([delta_calc[i].detach() for i in rows]),
                sigma_scale=1.0,
            )
        alpha = fit.alpha_at(dss)
        beta = fit.signal_power(dss, epsilon=eps, f_dark=f_dark, centric=centric)
        return CollectionSigmaDLossInputs(
            *ctx, alpha=alpha.to(dtype).detach(), beta_model=beta.to(dtype).detach()
        )

    def _per_refl(self, ctx) -> torch.Tensor:
        """Gaussian NLL of the difference about ``alpha * dF_calc`` with variance
        ``beta_model + sigma_diff**2``, per reflection and unreduced."""
        mask_all = ctx.mask[0]
        delta_obs, delta_calc, sigma_diff = self._difference_terms(ctx)
        delta_obs = torch.where(mask_all, delta_obs, torch.zeros_like(delta_obs))
        delta_calc = torch.where(mask_all, delta_calc, torch.zeros_like(delta_calc))
        sigma_diff = torch.where(mask_all, sigma_diff, torch.ones_like(sigma_diff))
        sigma_safe = sigma_diff.clamp(min=self._sigma_floor(sigma_diff, ctx.mask))
        var = ctx.beta_model.unsqueeze(0) + sigma_safe**2
        mean = ctx.alpha.unsqueeze(0) * delta_calc
        nll = gaussian_per_refl(delta_obs, mean, var, var_floor=0.0)
        # A single NaN would poison the whole gradient; 1e6 lets the step be rejected.
        return torch.where(torch.isfinite(nll), nll, torch.full_like(nll, 1e6))

    def maintenance(self) -> None:
        """Reset the estimator so it refits from the updated models on the next
        forward (``LossState`` calls this after each optimizer-step block)."""
        self._estimator.reset()

    def stats(self) -> Dict[str, StatEntry]:
        """Base collection X-ray stats plus the difference-power fit summary."""
        out = super().stats()
        fit = self._estimator.fit
        if fit is not None:
            lo, hi = fit.stol_range
            ends = (2.0 * torch.tensor([lo, hi], dtype=fit.coeffs.dtype)) ** 2
            alpha = fit.alpha_at(ends.to(fit.coeffs.device))
            out["difference_gamma"] = stat(float(fit.gamma), VERBOSITY_STANDARD)
            out["difference_alpha_low_res"] = stat(float(alpha[0]), VERBOSITY_STANDARD)
            out["difference_alpha_high_res"] = stat(float(alpha[1]), VERBOSITY_STANDARD)
        return out


# =========================================================================
# CollectionMLTarget
# =========================================================================


class CollectionMLTarget(CollectionXrayTarget):
    """
    Multi-dataset maximum-likelihood σ_A (Read MLF) target.

    The collection analogue of
    :class:`~torchref.refinement.targets.xray.ml_noalpha.MLNoAlphaXrayTarget`: instead
    of plain Rice's ``beta = sigma**2`` it uses one **shared** Luzzati model-error
    variance, fitted by maximum likelihood on the **pooled** free reflections of every
    data-model pair and mapped back onto the common HKL, so one per-reflection ``beta``
    serves all datasets. The estimator belongs to this target, not the scaler, which
    owns scaling only.

    Read MLF per reflection (``mean = |Fc|``, variance ``epsilon*beta``) via
    :func:`~torchref.base.targets.xray_likelihoods.rice_per_refl` on the ``(N, n_hkl)``
    stack, with ``beta`` broadcast over datasets; the base ``forward`` masks and sums it.
    ``beta`` is detached, so gradients reach the models only through ``F_calc``.

    Parameters
    ----------
    dataset_collection : DatasetCollection
    model_collection : ModelCollection
    scaler : ScalerBase
        Scaling layer applied to F_calc (``forward_mixed`` when available).
    use_work_set : bool
        Legacy bool; superseded by ``use_set``. If True, loss on the work set.
    use_set : str, optional
        Canonical 3-way subset selector ``"work"``/``"free"``/``"val"``.
    base_weight : float, optional
        Intrinsic X-ray up-weight applied to the summed work-set loss. Defaults
        to ``DEFAULT_BASE_WEIGHT`` (10.0) and is applied on the work set only.
    """

    name: str = "collection_ml_xray"

    # The correctly-calibrated σ_A likelihood is legitimately soft relative to
    # the geometry prior, so this collection target carries an intrinsic
    # up-weight (the single-dataset ML target exposes no such parameter).
    # TODO(weighting): stopgap — belongs in the weighting infrastructure, ideally
    # replaced by a per-cycle gradient-ratio (wxc-style) weight.
    DEFAULT_BASE_WEIGHT = 10.0

    def __init__(
        self,
        dataset_collection: "DatasetCollection",
        model_collection: "ModelCollection",
        scaler: "ScalerBase" = None,
        use_work_set: bool = True,
        use_set: str = None,
        base_weight: float = None,
    ):
        super().__init__(
            dataset_collection,
            model_collection,
            scaler=scaler,
            use_work_set=use_work_set,
            use_set=use_set,
        )
        self.base_weight = (
            self.DEFAULT_BASE_WEIGHT if base_weight is None else float(base_weight)
        )
        # The shared σ_A model-error variance is owned by the target.
        self._sigma_a = SigmaAEstimator()
        # Model-independent common-HKL geometry (multiplicity + d*²), cached.
        self._eps_common: torch.Tensor = None
        self._dss_common: torch.Tensor = None
        self._geom_key: int = None

    def _common_geom(self):
        """``(epsilon, d_star_sq)`` on the common HKL, cached per dark dataset."""
        dc = self._dataset_collection
        mc = self._model_collection
        data = dc[mc.dark_key]
        key = id(data)
        if self._eps_common is None or self._geom_key != key:
            sg = getattr(data, "spacegroup", None)
            eps = epsilon_from_hkl(data.hkl, sg)
            s = get_scattering_vectors(data.hkl, data.cell)
            dss = (torch.norm(s, dim=1) ** 2).to(eps.dtype)
            self._eps_common, self._dss_common, self._geom_key = eps, dss, key
        return self._eps_common, self._dss_common

    def _loss_inputs(self, recalc: bool = False):
        """The base's stack, plus the shared model-error variance this row needs.

        ``beta`` and ``epsilon`` are fitted **once** on the pooled free reflections of
        every data-model pair and mapped onto the common HKL, so one per-reflection
        variance serves every dataset -- and since they live on that common grid they
        broadcast over the dataset axis rather than being tiled.

        Detached, so gradients reach the models only through ``F_calc``. Fitted on the
        free set (``data.free`` excludes validation), and cached until
        :meth:`maintenance` resets it.
        """
        ctx = super()._loss_inputs(recalc=recalc)
        dc = self._dataset_collection
        eps_common, dss_common = self._common_geom()
        dtype = ctx.obs.dtype

        centric = dc.get_centric_flags()
        if centric is None:
            centric = torch.zeros(
                ctx.obs.shape[-1], dtype=torch.bool, device=ctx.obs.device
            )

        n_ds = len(ctx.keys)
        free = torch.cat([dc[k].free.mask for k in ctx.keys])
        est = self._sigma_a.get(
            ctx.obs.reshape(-1).to(dtype),
            # beta needs no gradient.
            ctx.model.detach().reshape(-1).to(dtype),
            centric.repeat(n_ds),
            eps_common.to(dtype).repeat(n_ds),
            dss_common.to(dtype).repeat(n_ds),
            free,
            out_epsilon=eps_common.to(dtype),
            target_dss=dss_common,
            # Always passed, as at every other call site: it is what makes sigma_A the
            # correlation with the noise-free amplitudes rather than with the noisy data.
            sigma_obs=ctx.sigma.reshape(-1).to(dtype),
        )
        return CollectionSigmaALossInputs(
            *ctx,
            centric=centric,
            beta=est.beta.to(dtype),
            epsilon=None if est.epsilon is None else est.epsilon.to(dtype),
        )

    def _per_refl(self, ctx) -> torch.Tensor:
        """Read MLF per reflection: Rice for acentrics, folded normal for centrics.

        TOTAL variance (``est.beta``, not ``beta_model``): this likelihood does not
        account for ``sigma_obs`` itself, so the measurement variance stays inside
        ``beta``.
        """
        Sigma = complex_var_from_beta(ctx.beta, ctx.epsilon)
        nll = rice_per_refl(ctx.obs, ctx.model, Sigma, ctx.centric)
        # A single NaN would poison the whole gradient; 1e6 lets the step be rejected.
        return torch.where(torch.isfinite(nll), nll, torch.full_like(nll, 1e6))

    def maintenance(self) -> None:
        """Invalidate the shared beta so it is re-estimated from the updated
        models on the next forward (``LossState`` calls this after each
        optimizer-step block)."""
        self._sigma_a.reset()

    def stats(self) -> Dict[str, StatEntry]:
        """Base collection X-ray stats plus shared-beta diagnostics."""
        out = super().stats()
        bb = self._sigma_a.beta_per_bin
        if bb is not None and bb.numel() > 0:
            out["beta_bin0"] = stat(bb[0].item(), VERBOSITY_STANDARD)
            out["beta_binN"] = stat(bb[-1].item(), VERBOSITY_STANDARD)
        return out
