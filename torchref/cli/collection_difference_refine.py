#!/usr/bin/env python3 -u

"""
Collection-based difference refinement: joint scaling with bulk solvent.

Uses ModelCollection / DatasetCollection / CollectionScaler so ONE set of scale
parameters (overall scale, anisotropy, bulk-solvent k_sol and falloff) is shared
across the dark and light datasets.

Writes refined dark and light models (PDB/CIF), a JSON summary, and a difference MTZ.
See :func:`write_results_mtz` for the columns and why each is where it is.

Examples
--------
::

    torchref.difference-refine \
        -dm dark.pdb -lm light.pdb \
        -dsf dark.mtz -lsf light.mtz \
        --fraction 0.37 -o output/
"""

# torch is imported inside the functions, after parse_args, so that --help does not
# wait for it; the annotations that name it stay strings.
from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

from torchref._logging import enabled, get_logger, quiet
from torchref.cli._choices import DEFAULT_DED_WEIGHT_SCHEME
from torchref.cli._common import (
    add_all_columns_arg,
    add_ded_weight_args,
    add_dual_model_args,
    add_general_args,
    add_metadata_args,
    add_outdir_arg,
    add_output_format_args,
    add_resolution_args,
    add_weights_arg,
    apply_metadata_args,
    build_dual_column_names,
    configure_logging,
    configure_unbuffered_output,
    difference_config_from_args,
    intensity_difference,
    load_model,
    load_reflection_data,
    parse_device_str,
    parse_weights,
    register_timing,
    validate_cif_files,
    validate_files,
)

if TYPE_CHECKING:
    import torch

configure_unbuffered_output()

# Named, not __name__: run as a script or with -m, this module is __main__, outside
# the torchref logger the CLI configures.
log = get_logger("torchref.cli.collection_difference_refine")

# ---------------------------------------------------------------------------
# Default target weights
# ---------------------------------------------------------------------------

# The difference rows are absent: --weight-schedule drives the one --difference-target
# selects, and main sets the other to zero.
DEFAULT_TARGET_WEIGHTS = {
    # The absolute channel. Zero by default: the difference refinement fixes the
    # dark model, so the overall level is already anchored and this term only adds
    # the systematic errors the difference cancels.
    "xray/ml": 0.0,
    # Registered only under --two-moment; harmless in the dict either way.
    "xray/two_moment": 1.0,
    # "geometry/bond": 1.0, # geometry restraint should never require tuning, so leave at 1.0
    # "geometry/angle": 1.0,
    # "geometry/torsion": 1.0,
    # "geometry/planarity": 1.0,
    # "geometry/chiral": 1.0,
    # "geometry/nonbonded": 1.0,
    # "geometry/ramachandran": 1.0,
    # "adp/simu": 1.0,
    # "adp/locality": 1.0,
    # "adp/sigd": 1.0,
    "similarity": 1.0,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def setup_model_collection(pdb_dark, pdb_light, fractions, cif, d_min, device):
    """Load models and create a ModelCollection."""
    from torchref.model.model_collection import ModelCollection

    model_dark = load_model(pdb_dark, max_res=d_min, device=device, cif=cif)
    model_light = load_model(pdb_light, max_res=d_min, device=device, cif=cif)

    mc = ModelCollection([model_dark, model_light], dark_key="dark")
    mc.add_dark()
    mc.add_timepoint("light", fractions=fractions)
    return mc


def setup_dataset_collection(sf_dark, sf_light, d_min, device, column_names_dark=None,
                             column_names_light=None, d_max=None):
    """Load reflection data, cut to ``d_min``..``d_max`` (Å), and scale it jointly."""
    from torchref import DatasetCollection

    data_dark = load_reflection_data(
        sf_dark, device=device, column_names=column_names_dark,
    )
    data_light = load_reflection_data(
        sf_light, device=device, column_names=column_names_light,
    )
    if d_min is not None or d_max is not None:
        data_dark.filter_by_resolution(d_min=d_min, d_max=d_max)
        data_light.filter_by_resolution(d_min=d_min, d_max=d_max)

    dc = DatasetCollection(device=device)
    dc.add_dataset("dark", data_dark)
    dc.add_dataset("light", data_light)
    dc.scale()
    return dc


def setup_scaler(dataset_collection, model_collection, device):
    """Create a CollectionScaler with per-component solvent models."""
    from torchref.scaling import CollectionScaler

    scaler = CollectionScaler(
        dataset_collection=dataset_collection,
        model_collection=model_collection,
        device=device,
    )
    scaler.initialize()
    scaler.screen_solvent_params_joint()
    scaler.refine_lbfgs_joint()
    return scaler


def setup_dark_scaler(model_dark, data_dark, device):
    """Scale the dark model alone against the dark data; the difference map's phases.

    The difference amplitude ``|Fo_light| - |Fo_dark|`` is already on one scale
    (:meth:`DatasetCollection.scale`) without reference to any model, so its phases need
    the dark state only. Fitting them without the light model keeps the difference map
    the same whether or not one is given. A fitted scaler rather than a bare
    ``angle(model(hkl))`` because bulk solvent contributes a phase at low resolution,
    which is exactly where difference density is largest.
    """
    from torchref import Scaler

    scaler = Scaler(model_dark, data_dark, device=device)
    scaler.initialize().refine_lbfgs()
    return scaler


def compute_rfactors(model, data, scaler, twin_index=None, twin_fraction=0.0):
    """Compute R-work/R-free with the scaler's own solvent model applied.

    Routes through ``rfactor_work_free`` — the shared source of truth used by the
    refinement targets — so the validity mask is applied and the validation set is
    excluded from both work and free, matching every other reported R-factor.

    Takes either scaler kind; see the branch below.

    Parameters
    ----------
    twin_index : torch.Tensor, optional
        Twin-mate row per reflection. Given it, the predicted amplitude is mixed by the
        twin law before the comparison, matching what a twin-aware target fitted. The
        untwinned amplitude against twinned observations reports a model that was never
        refined and is wrong by percentage points.
    twin_fraction : float, optional
        Minor-domain fraction used with ``twin_index``. Default 0.0 (no mixing).
    """
    import torch

    from torchref.base.metrics.rfactor import rfactor_work_free

    with torch.no_grad():
        hkl = data.hkl
        fcalc = model(hkl)
        # CollectionScaler needs fractions to mix components; a single-dataset
        # Scaler consumes structure factors directly.
        if hasattr(scaler, "forward_mixed"):
            fcalc_scaled = scaler.forward_mixed(fcalc, model.fractions)
        else:
            fcalc_scaled = scaler(fcalc)
        amp = torch.abs(fcalc_scaled)
        if twin_index is not None and twin_fraction:
            a = float(twin_fraction)
            amp = torch.sqrt(
                ((1.0 - a) * amp**2 + a * amp[twin_index] ** 2).clamp(min=0.0)
            )
        return rfactor_work_free(data, amp)


def _update_twin_fraction(twin_target, rf_twin):
    """Re-estimate the twin fraction from absolute intensities; update R-factor kwargs.

    The estimate pools the dark and light intensities against their untwinned model
    intensities (:meth:`CollectionTwinnedDifferenceIntensityTarget.estimate_twin_fraction`).
    The difference target's own gradient is not used: against a difference signal the
    fraction absorbs the light model's error and is biased toward 0.5.
    """
    est = twin_target.estimate_twin_fraction(apply=True)
    rf_twin["twin_fraction"] = est.twin_fraction
    log.info(
        f"  Twin fraction (absolute intensities, work set): {est.twin_fraction:.4f} "
        f"+- {est.stderr:.4f}"
    )
    if est.alternative_setting:
        log.warning(
            "Twin fraction: the data fit the twin law's other indexing setting far "
            "better (fraction near 1). Reindex the reflections with the twin law and "
            "refine again; the fraction reported here is meaningless."
        )
    return est


def warn_twin_free_leakage(dataset_collection, twin_index, twin_found):
    """Warn when free reflections have their twin mate in the working set.

    Under a twinned model a free reflection's prediction depends on its mate's
    intensity, so a mate in the working set leaks the free reflection into the fit and
    makes R-free optimistic. Assign free flags to twin pairs together.
    """
    import torch

    from torchref.base.reciprocal.twinning import twin_free_leakage

    for key in dataset_collection.keys():
        flags = dataset_collection[key].rfree_flags
        if flags is None:
            continue
        free = ~flags.to(torch.bool)
        frac, n_free = twin_free_leakage(free, twin_index, twin_found)
        if frac > 0.01:
            log.warning(
                f"  {key}: {100 * frac:.1f} % of {n_free} free reflections have their twin "
                "mate in the working set; R-free is optimistic under twinning. Use "
                "twin-aware free flags (mates in the same set)."
            )


def setup_loss_state(
    dataset_collection,
    model_collection,
    scaler,
    target_weights,
    device,
    similarity_alpha=2.0,
    two_moment=False,
    difference_target="difference",
    difference_config=None,
    twin_law=None,
    twin_fraction=0.0,
    twin_index=None,
    twin_found=None,
):
    """Build LossState with collection-aware targets.

    Geometry and ADP restraints are applied only to the light base model
    (the dark model is a frozen reference).

    Parameters
    ----------
    two_moment : bool, optional
        Also register the two-moment intensity target, which fits merged intensities
        under ``|F(alpha)|^2 + sigma_alpha^2 |dF|^2``. Requires I/SIGI on every
        dataset. Default False.
    difference_target : {"difference", "difference_sd", "difference_twin_i"}, optional
        Which difference row the weight schedule drives. ``difference`` and
        ``difference_sd`` are always registered; ``difference_twin_i`` only when
        ``twin_law`` is given. The rows not driven keep their weight in
        ``target_weights`` (zero by default).
    twin_law : str, optional
        Twin law as ``'h,-k,-h-l'``. Registers the twin-aware intensity difference row,
        whose model intensities are mixed by the law before comparison, so twinned data
        are fitted without detwinning them. Requires I/SIGI on every dataset.
    twin_fraction : float, optional
        Twin fraction in ``[0, 0.5]``. Default 0.0, which makes the twinned row
        numerically identical to ``difference_i``.
    twin_index, twin_found : torch.Tensor, optional
        Prebuilt :func:`~torchref.base.reciprocal.twinning.build_twin_index` result on
        the collection's hkl; built here from ``twin_law`` when omitted.
    difference_config : DifferencePowerConfig, optional
        Its ``gamma`` fixes the dark-amplitude exponent of the ``difference_sd`` fit.
    """
    from torchref.refinement import LossState
    from torchref.refinement.targets import TotalADPTarget, TotalGeometryTarget
    from torchref.refinement.targets.collection import (
        CollectionDifferenceSigmaDTarget,
        CollectionDifferenceTarget,
        CollectionMLTarget,
    )
    from torchref.refinement.targets.similarity import CoordinateSimilarityTarget

    state = LossState(device=device)

    model_light = model_collection.base_models[1]
    model_dark = model_collection.base_models[0]

    diff_target = CollectionDifferenceTarget(
        dataset_collection, model_collection, scaler=scaler,
    )
    diff_sd_target = CollectionDifferenceSigmaDTarget(
        dataset_collection,
        model_collection,
        scaler=scaler,
        difference_config=difference_config,
    )
    rows = {"difference": diff_target, "difference_sd": diff_sd_target}

    twin_target = None
    if twin_law is not None:
        from torchref.base.reciprocal.twinning import build_twin_index, parse_twin_law
        from torchref.refinement.targets.collection import (
            CollectionTwinnedDifferenceIntensityTarget,
        )

        if twin_index is None:
            # Built once per run: DatasetCollection canonicalises one shared ASU list
            # for every member, so the same permutation serves dark and every timepoint.
            twin_index, twin_found, _ = build_twin_index(
                dataset_collection.hkl,
                parse_twin_law(twin_law),
                dataset_collection.spacegroup,
            )
        twin_target = CollectionTwinnedDifferenceIntensityTarget(
            dataset_collection,
            model_collection,
            scaler=scaler,
            twin_index=twin_index,
            twin_found=twin_found,
            twin_fraction=twin_fraction,
        )
        rows["difference_twin_i"] = twin_target
    elif difference_target == "difference_twin_i":
        raise ValueError("--difference-target difference_twin_i needs --twin-law")

    selected_diff = rows[difference_target]
    ml_target = CollectionMLTarget(
        dataset_collection, model_collection, scaler=scaler,
    )
    geom_target = TotalGeometryTarget(model_light)
    adp_target = TotalADPTarget(model_light)

    similarity_target = CoordinateSimilarityTarget(
        model_dark=model_dark, model_light=model_light, alpha=similarity_alpha,
    )

    state.register_target("xray/difference", diff_target)
    state.register_target("xray/difference_sd", diff_sd_target)
    if twin_target is not None:
        # Match the intensity row's gradient norm to the amplitude difference row, as
        # the two-moment row does: the two differ by orders of magnitude in gradient,
        # and --weight-schedule was calibrated against the amplitude row.
        twin_target.calibrate_base_weight(
            diff_target, list(model_light.parameters())
        )
        state.register_target("xray/difference_twin_i", twin_target)
    state.register_target("xray/ml", ml_target)
    state.register_target("geometry", geom_target)
    state.register_target("adp", adp_target)
    state.register_target("similarity", similarity_target)

    if two_moment:
        from torchref.refinement.targets import CollectionTwoMomentIntensityTarget

        two_moment_target = CollectionTwoMomentIntensityTarget(
            dataset_collection, model_collection, scaler=scaler,
        )
        # Match intensity and amplitude gradient norms to balance the targets
        # against the geometry restraints despite their different units.
        two_moment_target.calibrate_base_weight(
            selected_diff, list(model_light.parameters())
        )
        state.register_target("xray/two_moment", two_moment_target)

    state.set_weights(target_weights)

    return state


def compute_bayes_extrapolated_amplitudes(
    Fobs_dark: torch.Tensor,
    Fobs_light: torch.Tensor,
    sig_dark: torch.Tensor,
    phi_dark: torch.Tensor,
    phi_mixed: torch.Tensor,
    f: float | torch.Tensor,
    *,
    snr: torch.Tensor,
    sig_light: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shrink the extrapolated amplitudes toward ``Fo_dark`` by their signal fraction.

    The posterior mean of the extrapolated deviation under a Gaussian prior of the
    fitted difference power::

        F_ext  = |F_dark e^(i phi_d) + dF / f|          (phase-aware amplitude)
        r      = F_ext - Fo_dark                       (~ dF / f)
        w      = snr / (1 + snr)
        F_extb = Fo_dark + w r

    The result is for viewing: it is biased toward the dark state by construction and
    is not a refinement target.

    Parameters
    ----------
    Fobs_dark, Fobs_light : Tensor (N,)
        Observed amplitudes.
    sig_dark : Tensor (N,)
        Sigma of ``Fobs_dark``, which the shrunk amplitude sits on.
    phi_dark, phi_mixed : Tensor (N,)
        Calculated phases (radians) for the dark and mixed models.
    f : float or Tensor
        Excited-state population fraction.
    snr : Tensor (N,)
        Per-reflection signal-to-noise ratio of the difference, from
        :func:`torchref.maps.ded_weights.difference_snr`.
    sig_light : Tensor (N,)
        Sigma of ``Fobs_light``; it enters the variance, not the weight.

    Returns
    -------
    tuple
        ``(F_ext_bayes, var_ext_bayes, w_shrinkage)`` -- the shrunk extrapolated
        amplitude, its first-order propagated measurement variance and the weight
        per reflection. The variance holds the model phases and the fitted weight
        fixed, so it excludes uncertainty in the fit, phases and occupancy.
    """
    import torch

    F_dark_phased = Fobs_dark * torch.exp(1j * phi_dark)
    F_light_phased = Fobs_light * torch.exp(1j * phi_mixed)
    z = F_dark_phased + (F_light_phased - F_dark_phased) / f
    F_ext = torch.abs(z)
    # snr / (1 + snr), written so an infinite SNR gives exactly 1 rather than inf/inf.
    w = 1.0 / (1.0 + 1.0 / snr)
    unit = z / F_ext.clamp_min(torch.finfo(Fobs_dark.dtype).tiny)
    a, b = 1.0 - 1.0 / f, 1.0 / f
    d_dark = a * (unit.conj() * torch.exp(1j * phi_dark)).real
    d_light = b * (unit.conj() * torch.exp(1j * phi_mixed)).real
    j_dark = (1.0 - w) + w * d_dark
    j_light = w * d_light
    var_ext_bayes = (
        j_dark.square() * sig_dark.square() + j_light.square() * sig_light.square()
    )
    zero_bound = ((1.0 - w) + w * abs(a)).square() * sig_dark.square() + (
        w * abs(b)
    ).square() * sig_light.square()
    # |z| has no derivative at z = 0; take the directional upper bound there.
    var_ext_bayes = torch.where(F_ext > 0, var_ext_bayes, zero_bound)
    # Shrink the amplitude toward Fo_dark -- scalar, so no phase interference.
    F_ext_bayes = Fobs_dark + w * (F_ext - Fobs_dark)
    return F_ext_bayes, var_ext_bayes, w


def _two_moment_columns(mc, dc, mask, ctx, *, weights, diff_Fobs, Fobs_dark, sig_dark,
                        all_columns=False):
    """Two-moment diagnostic columns, or an empty dict when the model is off.

    The observed light intensity carries a positive, phase-blind contamination
    ``sigma_alpha^2 |dF|^2`` from the spread of activation across crystals. Subtracting
    the model's estimate of it and converting back to an amplitude gives a difference
    amplitude that is comparable across datasets, which the raw one is not.

    ``ddF`` is the diagnostic that matters: smooth and featureless against resolution
    means the correction is collinear with a scale or overall-B error and should be
    distrusted; structure in it is the signal.

    The decontaminated amplitude goes through the dataset's own French-Wilson estimator,
    on the **full** reflection list, because subtracting the variance term pushes weak
    reflections negative and that is exactly where a naive ``sqrt(clamp(I, 0))`` is worst.

    Parameters
    ----------
    mask : torch.Tensor
        The dark-and-light validity intersection the writer uses; the returned columns
        are already reduced to it.
    ctx : dict
        The light-model intermediates of :func:`_phasing_columns`.
    weights, diff_Fobs, Fobs_dark, sig_dark : numpy.ndarray
        Masked quantities the writer has already computed, reused so the corrected
        columns are constructed exactly like their uncorrected counterparts.

    Returns
    -------
    dict
        ``{label: (values, MTZ type letter)}``.
    """
    import numpy as np
    import torch

    from torchref.io.datasets.french_wilson import french_wilson_auto

    data_light = dc["light"]
    if float(mc.sigma_alpha_sq) == 0.0 or data_light.I is None:
        return {}
    fcalc_dark_full, fcalc_mixed_full = ctx["fcalc_dark_full"], ctx["fcalc_mixed_full"]
    F_obs_dark_phased, Fcalc_diff_amp = ctx["F_obs_dark_phased"], ctx["Fcalc_diff_amp"]

    with torch.no_grad():
        # Full-size, so French-Wilson fits its prior to every working reflection.
        delta_F_full = fcalc_mixed_full - fcalc_dark_full
        variance_full = mc.sigma_alpha_sq * delta_F_full.abs() ** 2

        I_light_full, sig_I_full = data_light.get_corrected_intensities()
        I_corrected_full = I_light_full - variance_full

        held_out = None
        if data_light.rfree_flags is not None:
            held_out = ~data_light.rfree_flags.to(torch.bool)
            if data_light.validation_flags is not None:
                held_out = held_out | data_light.validation_flags.to(torch.bool)
        F_corr_full, sig_F_corr_full, _ = french_wilson_auto(
            I_corrected_full,
            sig_I_full,
            data_light.hkl,
            data_light.resolution,
            data_light.spacegroup or "P1",
            exclude_from_fit=held_out,
        )

        def _np(t):
            return t[mask].detach().cpu().numpy()

        variance = _np(variance_full)
        I_light = _np(I_light_full)
        sig_I_light = _np(sig_I_full)
        I_coherent = _np(fcalc_mixed_full.abs() ** 2)
        F_corr = _np(F_corr_full)
        sig_F_corr = _np(sig_F_corr_full)

    I_two_moment = I_coherent + variance
    dF_corr = F_corr - Fobs_dark
    ddF = dF_corr - diff_Fobs
    sig_dF_corr = np.sqrt(sig_F_corr**2 + sig_dark**2)

    # Use the modulus of the complex vector difference so the corrected
    # coefficient retains the phase rotation between the dark and light states.
    F_corr_phased = torch.as_tensor(
        F_corr, dtype=F_obs_dark_phased.real.dtype, device=F_obs_dark_phased.device
    ) * torch.exp(1j * ctx["phi_mixed"])
    Fobs_diff_phased_corr = (
        torch.abs(F_corr_phased - F_obs_dark_phased).detach().cpu().numpy()
    )

    amp_2_corr = (2 * Fobs_diff_phased_corr - Fcalc_diff_amp) * weights
    amp_1_corr = (Fobs_diff_phased_corr - Fcalc_diff_amp) * weights

    # The sigma_alpha^2-aware weight, on the same normalisation as the inverse-variance
    # weight the existing DED coefficients carry, so the two are directly comparable.
    w_two_moment = sig_I_light**2 / np.maximum(sig_I_light**2 + variance, 1e-12)

    columns = {
        # dF_corr times the selected weight, on the dark phases PHDELWT.
        "DELFWT_corr": (dF_corr * weights, "F"),
        "Fo_light_corr": (F_corr, "F"),
        "SIGFo_light_corr": (sig_F_corr, "Q"),
        "dF_corr": (dF_corr, "F"),
        "SIGdF_corr": (sig_dF_corr, "Q"),
        "ddF": (ddF, "F"),
    }
    if all_columns:
        columns.update({
            "Io_light": (I_light, "J"),
            "SIGIo_light": (sig_I_light, "Q"),
            "Ic_light_coh": (I_coherent, "J"),
            "Ic_light_2mom": (I_two_moment, "J"),
            "IVAR_ALPHA": (variance, "J"),
            "W_2MOM": (w_two_moment, "W"),
            "2mDFop-DFc_corr": (amp_2_corr, "F"),
            "mDFop-DFc_corr": (amp_1_corr, "F"),
        })
    return columns


def _difference_columns(
    data_dark,
    data_light,
    mask,
    hkl_np,
    *,
    Fobs_dark,
    sig_dark,
    Fobs_light,
    sig_light,
    Fcalc_dark,
    phases_dark,
    diff_Fobs,
    sig_diff,
    weights,
    weight_columns,
    kscale,
):
    """The difference map's amplitudes, phases and weights.

    ``dF``/``SIGdF`` is the signed amplitude difference ``|Fo_light| - |Fo_dark|`` with
    its propagated uncertainty, ``PHDELWT`` the **dark** model's phase it is carried on:
    the isomorphous difference Fourier, and the construction ``torchref.validate-ded``
    correlates against. ``DELFWT`` is ``dF`` times ``weights``, the ``--ded-weight``
    scheme, so Coot opens ``DELFWT``/``PHDELWT`` as the difference map. One weight
    column per registered scheme (``W_Q``, ``W_InVa``; MTZ type ``W``, mean one) sits
    beside it, so any other weighting is reproducible from the file:
    ``torchref.mtz2map -csf dF -cw W_InVa -cphi PHDELWT``.
    ``KSCALE`` (type ``R``) is the scaler's multiplicative factor from model to observed
    scale, so ``dF / KSCALE`` is in electrons and ``mtz2map --units electrons`` gives
    e/A^3.

    This layer needs no light-state model: the amplitude is ``|Fo_light| - |Fo_dark|``
    and the phase comes from the dark model. Keeping the light state's model out is the
    point -- a phased construction puts its phases into the observed amplitude, biasing
    the map toward the very model the experiment is testing.

    ``Fc_dark`` is the dark model's amplitude on the same fit as ``PHDELWT``.
    """
    import numpy as np

    n = len(hkl_np)

    def _flags(data):
        if data.rfree_flags is None:
            return np.ones(n, dtype=int)
        return data.rfree_flags[mask].cpu().numpy().astype(int)

    return {
        **{label: (hkl_np[:, i], "H") for i, label in enumerate("HKL")},
        "Fo_dark": (Fobs_dark, "F"),
        "SIGFo_dark": (sig_dark, "Q"),
        "Fo_light": (Fobs_light, "F"),
        "SIGFo_light": (sig_light, "Q"),
        "DELFWT": (diff_Fobs * weights, "F"),
        "PHDELWT": (phases_dark, "P"),
        "dF": (diff_Fobs, "F"),
        "SIGdF": (sig_diff, "Q"),
        **{name: (w, "W") for name, w in weight_columns.items()},
        "KSCALE": (kscale, "R"),
        "Fc_dark": (Fcalc_dark, "F"),
        # 1 = work, 0 = free. Both are kept: the two datasets can disagree, and
        # picking one would silently report an R-free against the wrong test set.
        "FreeR_flag_dark": (_flags(data_dark), "I"),
        "FreeR_flag_light": (_flags(data_light), "I"),
    }


def _phasing_columns(mc, scaler, hkl_all, mask, *, Fobs_dark_vals, Fobs_light_vals,
                     weights, all_columns=False):
    """The light data's model amplitude and phase, and the phased difference residuals.

    Everything here needs the light state's model and comes from the joint ``scaler``.
    ``Fc_light``/``PHFc_light`` are the scaled amplitude and phase of the mixed model,
    the model of the light data as ``Fc_dark`` is of the dark data.

    Under ``all_columns`` the phased difference residual coefficients come too --
    ``(|Fo_light e^{i phi_mixed} - Fo_dark e^{i phi_dark}| - |dFc|) * w`` on
    ``PHdFc``. These are a *different object* from the plain difference Fourier
    ``dF`` on ``PHDELWT``, not a refinement of it: the light state's model phases
    enter the observed amplitude, so they are model-biased where ``dF`` is not. They
    are kept because they are informative once that is understood, and gated because
    the name alone does not say it.

    Returns ``(columns, ctx)``. ``ctx`` carries the joint fit's intermediates the
    extrapolation and two-moment layers need, so nothing is computed twice.
    """
    import torch

    dark_model, mixed_model = mc.dark_model, mc["light"]
    with torch.no_grad():
        fcalc_dark_full, fcalc_mixed_full = (
            scaler.forward_mixed(model(hkl_all), model.fractions)
            for model in (dark_model, mixed_model)
        )
    fcalc_dark, fcalc_mixed = fcalc_dark_full[mask], fcalc_mixed_full[mask]
    fcalc_diff = fcalc_mixed - fcalc_dark

    phi_dark, phi_mixed = torch.angle(fcalc_dark), torch.angle(fcalc_mixed)
    F_obs_dark_phased = Fobs_dark_vals * torch.exp(1j * phi_dark)
    F_obs_light_phased = Fobs_light_vals * torch.exp(1j * phi_mixed)

    def _np(t):
        return t.detach().cpu().numpy()

    Fcalc_light = _np(torch.abs(fcalc_mixed))
    Fcalc_diff_amp = _np(torch.abs(fcalc_diff))
    columns = {
        "Fc_light": (Fcalc_light, "F"),
        "PHFc_light": (_np(phi_mixed.rad2deg()), "P"),
    }
    if all_columns:
        Fobs_diff_phased = _np(torch.abs(F_obs_light_phased - F_obs_dark_phased))
        columns.update({
            "2mDFop-DFc": ((2 * Fobs_diff_phased - Fcalc_diff_amp) * weights, "F"),
            "mDFop-DFc": ((Fobs_diff_phased - Fcalc_diff_amp) * weights, "F"),
            "PHdFc": (_np(torch.angle(fcalc_diff).rad2deg()), "P"),
            "dFc": (Fcalc_light - _np(torch.abs(fcalc_dark)), "F"),
            # The real modulus of the complex vector difference.
            "dFc_phased": (Fcalc_diff_amp, "F"),
        })

    ctx = {
        "fcalc_dark_full": fcalc_dark_full,
        "fcalc_mixed_full": fcalc_mixed_full,
        "phi_dark": phi_dark,
        "phi_mixed": phi_mixed,
        "F_obs_dark_phased": F_obs_dark_phased,
        "F_obs_light_phased": F_obs_light_phased,
        "Fcalc_diff_amp": Fcalc_diff_amp,
    }
    return columns, ctx


def _extrapolation_columns(
    mc,
    dc,
    hkl,
    *,
    Fobs_dark_vals,
    Fobs_light_vals,
    sig_dark_vals,
    sig_light_vals,
    ctx,
    rfree_flags_masked,
    snr_est,
):
    """Extrapolated light-state amplitudes and the maps to view them in.

    ``snr_est`` is the :class:`~torchref.maps.ded_weights.DifferenceSNR` of the
    light-minus-dark differences on the same reflections; ``None`` (the fit failed)
    writes the unshrunk amplitudes.

    Three constructions of the same quantity, all needing the light model:

    ``FEXT`` (shrunk), map ``FWT``/``PHWT``
        The phase-aware amplitude shrunk toward ``Fo_dark`` by the signal fraction of
        each reflection's difference (:func:`compute_bayes_extrapolated_amplitudes`),
        which quiets the reflections where the extrapolation is noisiest.
    ``FEXT_PHASED``, map ``2FEXT_PHASED-Fc``/``PHFEXT_PHASED``
        The unshrunk phase-aware amplitude.
    ``FEXT_SCALAR``, map ``2FEXT_SCALAR-Fc``/``PHFEXT_SCALAR``
        The classic ``(Fo_light - w_dark * Fo_dark) / w_light`` on amplitudes only.

    Each map is ``2 * FEXT - Fc`` with ``F_calc`` rescaled against *its own* amplitudes
    -- the three sets differ in overall scale -- so each costs one LBFGS scale fit, and
    each takes the phase of its own fit: the scaler contributes one through ``f_sol``,
    so pairing these coefficients with another fit's phase would be wrong.
    """
    import torch

    from torchref import ReflectionData, Scaler
    from torchref.base.metrics.rfactor import rfactor_work_free

    data_light = dc["light"]
    fractions = mc["light"].fractions.detach()
    w_dark, w_light = fractions[0], fractions[1]

    def _fit(amp, sig):
        """Rescale the light model against one set of extrapolated amplitudes."""
        with quiet():
            data = ReflectionData.from_tensors(
                hkl=hkl, F=amp, F_sigma=sig,
                cell=data_light.cell, spacegroup=data_light.spacegroup,
                rfree_flags=rfree_flags_masked, device=str(hkl.device),
            )
            sc = Scaler(mc.base_models[1], data, device=hkl.device)
            sc.initialize().refine_lbfgs()
        return data, sc(mc.base_models[1](hkl))

    # The propagated sigma of the unshrunk extrapolations.
    sig_light_extra = torch.sqrt(
        sig_light_vals**2 + w_dark**2 * sig_dark_vals**2
    ) / w_light

    if snr_est is not None:
        snr, source = snr_est.snr, snr_est.source
    else:
        snr = torch.full_like(Fobs_dark_vals, float("inf"))
        source = "none"
    F_ext_bayes_amp, var_ext_bayes, w_shrinkage = compute_bayes_extrapolated_amplitudes(
        Fobs_dark_vals,
        Fobs_light_vals,
        sig_dark_vals,
        ctx["phi_dark"],
        ctx["phi_mixed"],
        w_light,
        snr=snr,
        sig_light=sig_light_vals,
    )
    F_light_extra = (
        ctx["F_obs_light_phased"] - w_dark * ctx["F_obs_dark_phased"]
    ) / w_light
    F_light_scalar = (Fobs_light_vals - w_dark * Fobs_dark_vals) / w_light
    constructions = (
        ("", "Bayes", F_ext_bayes_amp, torch.sqrt(var_ext_bayes)),
        ("_PHASED", "Phase-aware", torch.abs(F_light_extra), sig_light_extra),
        ("_SCALAR", "Scalar", F_light_scalar, sig_light_extra),
    )

    def _np(t):
        return t.detach().cpu().numpy()

    columns = {}
    for suffix, name, amp, sig in constructions:
        data, F_calc = _fit(amp, sig)
        amp_calc = torch.abs(F_calc)
        # The shrunk map keeps the labels Coot opens by default.
        map_label, phase_label = (
            (f"2FEXT{suffix}-Fc", f"PHFEXT{suffix}") if suffix else ("FWT", "PHWT")
        )
        columns.update({
            f"FEXT{suffix}": (_np(amp), "F"),
            f"SIGFEXT{suffix}": (_np(sig), "Q"),
            map_label: (_np(2 * amp - amp_calc), "F"),
            phase_label: (_np(torch.angle(F_calc).rad2deg()), "P"),
        })
        if enabled(log, logging.INFO):
            log.info(f"  {name} extrapolation R: {rfactor_work_free(data, amp_calc)}")

    diagnostics = {
        "shrinkage_source": source,
        "w_shrinkage_mean": float(w_shrinkage.mean().item()),
        "w_shrinkage_min": float(w_shrinkage.min().item()),
    }
    log.info(
        f"  Shrinkage: SNR from {source} differences, "
        f"mean w(h) = {diagnostics['w_shrinkage_mean']:.3f}, "
        f"min w(h) = {diagnostics['w_shrinkage_min']:.3g}"
    )
    return columns, diagnostics


# One history line per MTZ dataset, in the order they are written. MTZ history lines
# are at most 80 characters.
_MTZ_DATASET_HISTORY = {
    "observed": "observed: Fo_dark, Fo_light and flags on the shared scale; Fc_dark",
    "difference": "difference: DELFWT/PHDELWT = weighted dF; dF, SIGdF, W_Q, W_InVa",
    "light_model": "light_model: Fc_light/PHFc_light, the mixed dark+light model",
    "extrapolated_light": (
        "extrapolated_light: FWT/PHWT = 2*FEXT-Fc (shrunk), FEXT_PHASED, FEXT_SCALAR"
    ),
    "two_moment": "two_moment: difference columns with the two-moment correction",
}


def _annotate_mtz(filename, datasets, program="difference-refine"):
    """Group the columns of a written MTZ into named datasets and describe them.

    The column labels are left alone -- Coot's auto-open looks for ``FWT``/``PHWT`` by
    label and ignores the dataset -- so the grouping is what tells a reader which map a
    standard label belongs to: the column chooser shows ``/torchref/<dataset>/FWT``,
    and ``gemmi mtz`` or ``mtzdump`` print the history lines.

    Parameters
    ----------
    filename : str
        MTZ written by reciprocalspaceship, with all columns in one dataset. Rewritten
        in place.
    datasets : dict[str, str]
        Column label to dataset name. Unlisted columns, Miller indices included, stay
        in ``observed``.
    program : str
        The ``torchref.<program>`` named in the first history line.
    """
    import gemmi

    mtz = gemmi.read_mtz_file(filename)
    base = mtz.datasets[0]
    base.project_name = "torchref"
    base.crystal_name = "torchref"
    base.dataset_name = "observed"

    for name in dict.fromkeys(datasets.values()):
        mtz.add_dataset(name)
    # Filled in afterwards: ``add_dataset`` returns a reference into a vector that the
    # next call may reallocate, so writes through it can be lost.
    base = mtz.datasets[0]
    ids = {}
    for ds in mtz.datasets:
        ds.project_name = base.project_name
        ds.crystal_name = base.crystal_name
        ds.cell = base.cell
        ds.wavelength = base.wavelength
        ids[ds.dataset_name] = ds.id
    for col in mtz.columns:
        if col.label in datasets:
            col.dataset_id = ids[datasets[col.label]]

    mtz.history = [
        f"torchref {program} map coefficients, grouped by dataset:",
        *(_MTZ_DATASET_HISTORY[name] for name in ids),
    ]
    mtz.write_to_file(filename)


def write_results_mtz(
    dc,
    dark_model,
    scaler,
    filename,
    *,
    mc=None,
    joint_scaler=None,
    all_columns=False,
    ded_weight=DEFAULT_DED_WEIGHT_SCHEME,
    difference_config=None,
    program="difference-refine",
):
    """Write the difference map, and map coefficients when a light model is given.

    The default output is the difference map on the dark model's phases
    (:func:`_difference_columns`). It needs no light-state model, and takes its phases
    from the dark-only ``scaler`` either way, so the difference map does not depend on
    whether a light model is given. Given ``mc`` and ``joint_scaler``, the light-state,
    extrapolated and two-moment layers follow (:func:`_phasing_columns`,
    :func:`_extrapolation_columns`), grouped into MTZ datasets by
    :func:`_annotate_mtz`. Coot auto-opens ``FWT``/``PHWT``, which here is the
    *extrapolated light-state* map, not a ``2mFo-DFc``.

    Parameters
    ----------
    dc : DatasetCollection
        Dark and light data, already inter-scaled by :meth:`DatasetCollection.scale`.
    dark_model : Model
        Supplies ``Fc_dark`` and the phases the difference map is carried on.
    scaler : Scaler
        Scales ``dark_model`` against the dark data alone (:func:`setup_dark_scaler`).
    filename : str
        Output MTZ path.
    mc : ModelCollection, optional
        The dark+light collection. Absent means difference map only.
    joint_scaler : CollectionScaler, optional
        Scales ``mc`` against both datasets; required with ``mc``.
    all_columns : bool
        Also write the alternatives within each layer.
    ded_weight : str, optional
        Weight scheme ``DELFWT`` and the model-phased and two-moment difference columns
        carry; one of :data:`torchref.maps.ded_weights.SCHEMES`.
    difference_config : DifferencePowerConfig, optional
        Its ``gamma`` fixes the ``F_dark`` exponent of the ``q`` scheme and its
        ``sigma_scale`` the scale on the reported sigmas of the SNR the ``q`` weights
        and the extrapolation share.
    program : str
        The tool named in the MTZ history, ``torchref.<program>``.

    Returns
    -------
    dict
        Diagnostics worth recording outside the file: the ``q``-weight fit under
        ``ded_weights`` and, with a light model, the extrapolation shrinkage's
        ``shrinkage_source`` and mean and least ``w(h)``, which say whether the default
        extrapolated map is over-shrunk.
    """
    import reciprocalspaceship as rs
    import torch

    from torchref.maps.ded_weights import (
        WEIGHT_COLUMNS,
        DedWeightFallbackWarning,
        all_ded_weights,
        difference_snr,
    )

    data_dark = dc["dark"]
    data_light = dc["light"]

    hkl_all = data_dark.hkl
    Fobs_dark_full, sig_dark_full = data_dark.get_corrected_data()
    Fobs_light_full, sig_light_full = data_light.get_corrected_data()

    mask = data_dark.masks().to(torch.bool) & data_light.masks().to(torch.bool)
    hkl = hkl_all[mask]
    Fobs_dark_vals = Fobs_dark_full[mask]
    Fobs_light_vals = Fobs_light_full[mask]
    sig_dark_vals = sig_dark_full[mask]
    sig_light_vals = sig_light_full[mask]
    rfree_flags_masked = (
        data_light.rfree_flags[mask] if data_light.rfree_flags is not None else None
    )

    # Fcalc on the full HKL list then masked, because the scaler was fitted on the
    # full dataset.
    with torch.no_grad():
        fcalc_dark = scaler(dark_model(hkl_all))[mask]

    hkl_np = hkl.cpu().numpy()
    Fobs_dark = Fobs_dark_vals.cpu().numpy()
    Fobs_light = Fobs_light_vals.cpu().numpy()
    sig_dark = sig_dark_vals.cpu().numpy()
    sig_light = sig_light_vals.cpu().numpy()
    Fcalc_dark = torch.abs(fcalc_dark).detach().cpu().numpy()
    phases_dark = torch.angle(fcalc_dark).rad2deg().cpu().numpy()

    diff_t = Fobs_light_vals - Fobs_dark_vals
    sig_diff_t = torch.sqrt(sig_dark_vals**2 + sig_light_vals**2)
    delta_I, sig_delta_I = intensity_difference(data_dark, data_light, mask)
    snr_inputs = dict(
        delta_obs=diff_t,
        sigma_diff=sig_diff_t,
        hkl=hkl,
        cell=data_dark.cell,
        spacegroup=data_dark.spacegroup,
        f_dark=Fobs_dark_vals,
        delta_intensity=delta_I,
        sigma_delta_intensity=sig_delta_I,
        gamma=difference_config.gamma if difference_config is not None else None,
        sigma_scale=(
            difference_config.sigma_scale if difference_config is not None else 1.0
        ),
    )
    # One fit serves the weights and the extrapolation, with one failure policy: when it
    # cannot be made, the q weights fall back to inverse variance and the extrapolated
    # amplitudes are written unshrunk.
    try:
        snr_est = difference_snr(**snr_inputs)
    except ValueError as err:
        snr_est = err
        # The q-weight fallback warns for itself; this one covers the extrapolation.
        warnings.warn(
            f"difference SNR fit failed ({err}); the extrapolated amplitudes are "
            "written unshrunk",
            DedWeightFallbackWarning,
            stacklevel=2,
        )
    all_w = all_ded_weights(**snr_inputs, snr_estimate=snr_est)
    selected = all_w[ded_weight]
    weights = selected.weights.detach().cpu().numpy()
    diff_Fobs = diff_t.detach().cpu().numpy()
    sig_diff = sig_diff_t.detach().cpu().numpy()
    weight_columns = {
        WEIGHT_COLUMNS[name]: all_w[name].weights.detach().cpu().numpy()
        for name in WEIGHT_COLUMNS
    }
    kscale = scaler.multiplicative_scale()[mask].detach().cpu().numpy()
    q_diag = all_w["q"].diagnostics
    diagnostics = {
        "ded_weights": {
            "scheme": ded_weight,
            "applied": selected.applied,
            "q": q_diag,
        }
    }
    log.info(f"  Difference weights: {ded_weight} (applied: {selected.applied})")
    if "fallback_reason" in q_diag:
        log.info(f"  q-weight fallback: {q_diag['fallback_reason']}")
    else:
        if "sigma_scale_fallback" in q_diag:
            log.info(f"  q-weight sigma scale: {q_diag['sigma_scale_fallback']}")
        k_how = "fitted" if q_diag["sigma_scale_fitted"] else "fixed"
        log.info(
            f"  q-weight fit on {q_diag['source']} differences: "
            f"gamma = {q_diag['gamma']:.3f}, "
            f"sigma scale k = {q_diag['sigma_scale']:.3f} ({k_how}), "
            f"centric factor = {q_diag['centric_factor']:.3f}, "
            f"weights {q_diag['weight_min']:.3f}-{q_diag['weight_max']:.3f} "
            f"before normalisation"
        )

    columns = _difference_columns(
        data_dark,
        data_light,
        mask,
        hkl_np,
        Fobs_dark=Fobs_dark,
        sig_dark=sig_dark,
        Fobs_light=Fobs_light,
        sig_light=sig_light,
        Fcalc_dark=Fcalc_dark,
        phases_dark=phases_dark,
        diff_Fobs=diff_Fobs,
        sig_diff=sig_diff,
        weights=weights,
        weight_columns=weight_columns,
        kscale=kscale,
    )
    datasets = dict.fromkeys(
        ["DELFWT", "PHDELWT", "dF", "SIGdF", *weight_columns, "KSCALE"], "difference"
    )

    if mc is not None:
        phase_cols, ctx = _phasing_columns(
            mc, joint_scaler, hkl_all, mask,
            Fobs_dark_vals=Fobs_dark_vals, Fobs_light_vals=Fobs_light_vals,
            weights=weights, all_columns=all_columns,
        )
        columns.update(phase_cols)
        datasets.update(dict.fromkeys(phase_cols, "light_model"))

        ext_cols, ext_diagnostics = _extrapolation_columns(
            mc,
            dc,
            hkl,
            Fobs_dark_vals=Fobs_dark_vals,
            Fobs_light_vals=Fobs_light_vals,
            sig_dark_vals=sig_dark_vals,
            sig_light_vals=sig_light_vals,
            ctx=ctx,
            rfree_flags_masked=rfree_flags_masked,
            snr_est=None if isinstance(snr_est, ValueError) else snr_est,
        )
        diagnostics.update(ext_diagnostics)
        columns.update(ext_cols)
        datasets.update(dict.fromkeys(ext_cols, "extrapolated_light"))

        tm_cols = _two_moment_columns(
            mc, dc, mask, ctx, weights=weights, diff_Fobs=diff_Fobs,
            Fobs_dark=Fobs_dark, sig_dark=sig_dark, all_columns=all_columns,
        )
        columns.update(tm_cols)
        datasets.update(dict.fromkeys(tm_cols, "two_moment"))

    df = rs.DataSet(
        {name: values for name, (values, _) in columns.items()},
        cell=data_dark.cell.data.cpu().tolist(),
        spacegroup=data_dark.spacegroup.hm,
    )
    # Carry MTZ types with the values; infer_mtz_dtypes also checks the
    # result using the canonical writer's rules.
    for name, (_, letter) in columns.items():
        df[name] = df[name].astype(letter)
    df = df.infer_mtz_dtypes()
    df.set_index(["H", "K", "L"], inplace=True)
    df.write_mtz(filename)
    _annotate_mtz(filename, datasets, program=program)

    if enabled(log, logging.INFO):
        print(f"  Results MTZ written to {filename} ({len(columns)} columns)")
        for name in dict.fromkeys(["observed", *datasets.values()]):
            print(f"    {_MTZ_DATASET_HISTORY[name]}")
        if mc is not None:
            fractions = mc["light"].fractions.detach()
            print(f"  w_dark={fractions[0].item():.3f}, "
                  f"w_light={fractions[1].item():.3f}")

    return diagnostics


def optimize_lbfgs(state, parameters, max_iter, nsteps, n_clean):
    """Run a block of LBFGS optimisation steps via :meth:`LossState.step`.

    ``state.step`` handles the closure, NaN validation, and automatically
    disables ``requires_grad`` on any loss-relevant leaves outside
    ``parameters`` — in particular the dark model's leaves, which appear in
    the difference target's autograd graph but are intentionally not in the
    optimizer's intent. The dark model effectively becomes a frozen
    reference at the autograd level for the duration of each step.
    """
    import torch

    parameters = list(parameters)

    def _make_optimizer():
        return torch.optim.LBFGS(
            parameters, max_iter=max_iter, line_search_fn="strong_wolfe"
        )

    optimizer = _make_optimizer()
    for i in range(nsteps):
        if i > 0 and i % n_clean == 0:
            # Periodic LBFGS curvature-history reset.
            optimizer = _make_optimizer()
        state.step(
            optimizer, context="collection_difference_refine.optimize_lbfgs"
        )
        if enabled(log, logging.INFO):
            with torch.no_grad():
                loss = state.aggregate()
                log.info(f"    LBFGS step {i + 1}/{nsteps}, loss: {loss.item():.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    """Entry point for ``torchref.difference-refine``; returns the exit code."""
    parser = argparse.ArgumentParser(
        prog="torchref.difference-refine",
        description="Collection-based difference refinement with joint "
                    "scaling and bulk solvent correction.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  torchref.difference-refine \\
      -dm dark.pdb -lm light.pdb \\
      -dsf dark.mtz -lsf light.mtz \\
      --fraction 0.37 -o output/
        """,
    )

    add_dual_model_args(parser)

    output = parser.add_argument_group("Output")
    add_outdir_arg(output, help="Output directory for refined structures and maps")
    add_output_format_args(output)
    add_metadata_args(output)
    add_all_columns_arg(output)
    add_ded_weight_args(output)

    refine = parser.add_argument_group("Refinement")
    refine.add_argument(
        "--difference-target",
        choices=("difference", "difference_sd", "difference_twin_i"),
        default="difference",
        help="Difference row the weight schedule drives: 'difference' is the Gaussian "
        "under the measurement variance, 'difference_sd' centres on "
        "alpha*dF_calc with the model's unexplained power added to the variance "
        "(default: difference).",
    )
    refine.add_argument(
        "--weight-schedule", type=str, default="5,3,2",
        help="Comma-separated difference-target weights applied in "
             "sequence each macro-cycle (default: '5,3,2')",
    )
    refine.add_argument(
        "--n-cycles", type=int, default=3,
        help="Number of macro-cycles (default: 3)",
    )
    refine.add_argument(
        "--n-steps", type=int, default=2,
        help="L-BFGS optimiser steps per --weight-schedule entry (default: 2)",
    )
    refine.add_argument(
        "--max-iter", type=int, default=100,
        help="Max L-BFGS iterations in each of the --n-steps optimiser steps "
             "(default: 100)",
    )
    refine.add_argument(
        "--n-clean", type=int, default=2,
        help="Reset LBFGS history every N steps (default: 2)",
    )
    add_weights_arg(refine, default_weights=DEFAULT_TARGET_WEIGHTS)
    refine.add_argument(
        "--refine-fractions", action="store_true", default=False,
        help="Refine population fractions during optimisation (default: frozen)",
    )
    refine.add_argument(
        "--similarity-weight", type=float, default=1.0,
        help="Weight for dark/light coordinate similarity restraint "
             "(0 to disable, default: 1.0)",
    )
    two_moment = parser.add_argument_group("Activation heterogeneity (two-moment model)")
    two_moment.add_argument(
        "--two-moment", action="store_true", default=False,
        help="Fit merged intensities with |F(alpha)|^2 + sigma_alpha^2 |dF|^2, "
             "which accounts for crystal-to-crystal spread in activation. "
             "Requires I/SIGI columns in both reflection files.",
    )
    two_moment.add_argument(
        "--lambda-twin", type=float, default=0.0,
        help="Activation dispersion as a fraction of its maximum, in [0, 1]: "
             "sigma_alpha^2 = alpha (1 - alpha) * lambda. 0 (default) is the "
             "coherent model and reproduces the amplitude-only result. Needs "
             "--two-moment: the dispersion belongs in the predicted intensity, not "
             "in a weight.",
    )
    two_moment.add_argument(
        "--refine-lambda-twin", action="store_true", default=False,
        help="Refine --lambda-twin instead of holding it fixed. Off by default: "
             "the sigma_alpha^2 term is smooth and positive, so it is collinear "
             "with a scale or overall-B error and can absorb one.",
    )

    refine.add_argument(
        "--similarity-alpha", type=float, default=2.0,
        help="Log prior odds for spike-and-slab similarity restraint. "
             "Higher = stronger denoising (default: 2.0)",
    )

    twinning = parser.add_argument_group("Crystallographic twinning")
    twinning.add_argument(
        "--twin-law", type=str, default=None,
        help="Twin law, e.g. 'h,-k,-h-l'. Registers the twin-aware intensity "
             "difference row 'difference_twin_i', whose model intensities are mixed "
             "by the law before comparison, so twinned data are fitted without "
             "detwinning them. Needs I/SIGI on every dataset. NOT related to "
             "--lambda-twin, which is the activation dispersion.",
    )
    twinning.add_argument(
        "--twin-fraction", type=float, default=0.0,
        help="Twin fraction (second domain's volume fraction) in [0, 0.5]. Default "
             "0.0, which makes the twinned row numerically identical to difference_i.",
    )
    twinning.add_argument(
        "--refine-twin-fraction", action="store_true", default=False,
        help="Estimate the twin fraction from the absolute dark and light intensities "
             "(free per-shell scale and offset, work set) before the first round and "
             "after every scaler refit; --twin-fraction is then only reported until "
             "the first estimate. Never fitted through the difference target, whose "
             "gradient is biased toward 0.5 by the light model's error.",
    )

    res = parser.add_argument_group("Resolution")
    add_resolution_args(res)

    add_general_args(parser)

    args = parser.parse_args()
    configure_logging(args)

    import torch

    from torchref.utils.serialization import convert_to_serializable

    register_timing()

    # --- Parse fractions ---
    if args.fraction == 1.0:
        print(
            "Error: --fraction must be below 1 for difference refinement",
            file=sys.stderr,
        )
        return 1
    fractions = [1.0 - args.fraction, args.fraction]

    if not (0.0 <= args.twin_fraction <= 0.5):
        print(
            f"Error: --twin-fraction must lie in [0, 0.5] (got {args.twin_fraction}).",
            file=sys.stderr,
        )
        return 1
    if args.twin_law is None and (args.twin_fraction > 0.0 or args.refine_twin_fraction):
        print(
            "Error: --twin-fraction/--refine-twin-fraction need --twin-law. Without a "
            "twin law there is no twinned row to apply them to, and silently ignoring "
            "them would hide a twinned refinement that never happened.",
            file=sys.stderr,
        )
        return 1
    if args.twin_law is not None and args.difference_target != "difference_twin_i":
        print(
            "Error: --twin-law was given but --difference-target is "
            f"'{args.difference_target}'. The twinned row would be registered at weight "
            "zero and the schedule would drive an untwinned target, so the twinning "
            "would have no effect. Pass --difference-target difference_twin_i.",
            file=sys.stderr,
        )
        return 1

    if not (0.0 <= args.lambda_twin <= 1.0):
        print(
            f"Error: --lambda-twin must lie in [0, 1] (got {args.lambda_twin})",
            file=sys.stderr,
        )
        return 1
    if (args.lambda_twin > 0.0 or args.refine_lambda_twin) and not args.two_moment:
        # Activation heterogeneity changes the predicted mean intensity. Treating
        # it as measurement variance downweights the reflections carrying the signal.
        print(
            "Error: --lambda-twin needs --two-moment. The dispersion enters the predicted "
            "intensity, not a weight: as a variance it down-weights the reflections whose "
            "difference signal is largest, which measurably worsens the recovered "
            "displacement.",
            file=sys.stderr,
        )
        return 1

    # --- Parse weight schedule ---
    try:
        weight_schedule = [float(x) for x in args.weight_schedule.split(",")]
        if not weight_schedule:
            raise ValueError
    except ValueError:
        print("Error: --weight-schedule must be comma-separated floats",
              file=sys.stderr)
        return 1

    # --- Parse and merge target weights ---
    target_weights = dict(DEFAULT_TARGET_WEIGHTS)
    difference_key = f"xray/{args.difference_target}"
    target_weights["xray/difference"] = 0.0
    target_weights["xray/difference_sd"] = 0.0
    target_weights["xray/difference_twin_i"] = 0.0
    target_weights[difference_key] = weight_schedule[0]
    target_weights["similarity"] = args.similarity_weight
    user_weights, err = parse_weights(args.weights)
    if err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    if difference_key in user_weights:
        print(
            f"Error: --weights cannot set '{difference_key}': --weight-schedule "
            "drives it every round.",
            file=sys.stderr,
        )
        return 1
    target_weights.update(user_weights)

    # --- Validate input files ---
    rc = validate_files([
        (args.dark_model, "Dark model"),
        (args.light_model, "Light model"),
        (args.dark_structure_factor, "Dark structure factor"),
        (args.light_structure_factor, "Light structure factor"),
    ])
    if rc:
        return rc
    rc = validate_cif_files(args.cif)
    if rc:
        return rc

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    device = parse_device_str(args.device)
    # --- Header ---
    log.info("=" * 72)
    log.info("TorchRef Collection Difference Refinement")
    log.info("=" * 72)
    log.info(f"Dark model:        {args.dark_model}")
    log.info(f"Light model:       {args.light_model}")
    log.info(f"Dark data:         {args.dark_structure_factor}")
    log.info(f"Light data:        {args.light_structure_factor}")
    frac_mode = "refinable" if args.refine_fractions else "frozen"
    log.info(f"Fractions:         dark={fractions[0]}, light={fractions[1]} ({frac_mode})")
    if args.two_moment:
        lam_mode = "refinable" if args.refine_lambda_twin else "fixed"
        log.info(f"Activation spread: lambda_twin={args.lambda_twin} ({lam_mode})")
    log.info(f"Output:            {outdir}")
    log.info(f"Device:            {device}")
    if args.dmin:
        log.info(f"Resolution cutoff: {args.dmin:.2f} A")
    if args.cif:
        log.info(f"CIF restraints:    {', '.join(args.cif)}")
    log.info(f"Weight schedule:   {weight_schedule} x {args.n_cycles} cycles")
    log.info(f"LBFGS steps/weight: {args.n_steps}  (max_iter={args.max_iter})")
    log.info("")
    log.info("Target weights:")
    for wk, wv in sorted(target_weights.items()):
        log.info(f"  {wk}: {wv}")
    log.info("=" * 72)
    log.info("")

    # --- Setup data ---
    log.info("Loading reflection data...")

    col_dark, col_light = build_dual_column_names(args)

    dc = setup_dataset_collection(
        args.dark_structure_factor, args.light_structure_factor,
        args.dmin, device,
        column_names_dark=col_dark, column_names_light=col_light, d_max=args.dmax,
    )
    data_dark = dc["dark"]
    data_light = dc["light"]
    # The models' FFT grid has to reach the data, so without --dmin it follows them.
    d_min = args.dmin or min(data_dark.d_min, data_light.d_min)

    # --- Setup models ---
    log.info("Setting up models...")

    mc = setup_model_collection(
        args.dark_model, args.light_model, fractions, args.cif, d_min, device,
    )
    dark = mc.dark_model            # _SharedMixedModel (fractions=[1, 0])
    mixed = mc["light"]             # _SharedMixedModel (fractions=[1-f, f] from --fraction)
    model_dark = mc.base_models[0]  # ModelFT (for output)
    model_light = mc.base_models[1] # ModelFT (for output)

    if args.refine_fractions:
        mixed.unfreeze_fractions()
    else:
        mixed.freeze_fractions()

    if enabled(log, logging.INFO):
        # Compare R-free flags between datasets
        if data_dark.rfree_flags is not None and data_light.rfree_flags is not None:
            rfree_d = data_dark.rfree_flags.bool()
            rfree_l = data_light.rfree_flags.bool()
            n_agree = (rfree_d == rfree_l).sum().item()
            n_total = len(rfree_d)
            n_free_d = (~rfree_d).sum().item()
            n_free_l = (~rfree_l).sum().item()
            log.info(f"  R-free flags: dark={n_free_d} free, light={n_free_l} free, "
                     f"agreement={n_agree}/{n_total} ({100*n_agree/n_total:.1f}%)")

    # --- Setup scaler ---
    log.info("Setting up joint scaler...")

    scaler = setup_scaler(dc, mc, device)

    # Built here rather than inside setup_loss_state so the INITIAL R-factors are
    # already reported in the space the target will fit: an untwinned amplitude against
    # twinned observations is wrong by percentage points, which would make the twinned
    # run look like a failure and the untwinned one look better than it is.
    twin_index = twin_found = None
    rf_twin = {}
    if args.twin_law is not None:
        from torchref.base.reciprocal.twinning import build_twin_index, parse_twin_law

        twin_index, twin_found, twin_self = build_twin_index(
            dc.hkl, parse_twin_law(args.twin_law), dc.spacegroup
        )
        rf_twin = {"twin_index": twin_index, "twin_fraction": args.twin_fraction}
        log.info(
            f"Twin law {args.twin_law}: mate measured for {int(twin_found.sum())}/"
            f"{len(twin_found)} reflections "
            f"({100.0 * float(twin_found.float().mean()):.1f} %), "
            f"{int(twin_self.sum())} self-mapped (twinning is the identity on those)"
        )

    if enabled(log, logging.INFO):
        r_work_d, r_free_d = compute_rfactors(dark, data_dark, scaler, **rf_twin)
        r_work_l, r_free_l = compute_rfactors(mixed, data_light, scaler, **rf_twin)
        r_work_dl, r_free_dl = compute_rfactors(dark, data_light, scaler, **rf_twin)
        log.info(f"  Initial R-factor (dark  vs dark data):  R_work={r_work_d:.4f}  R_free={r_free_d:.4f}")
        log.info(f"  Initial R-factor (mixed vs light data): R_work={r_work_l:.4f}  R_free={r_free_l:.4f}")
        log.info(f"  Initial R-factor (dark  vs light data): R_work={r_work_dl:.4f}  R_free={r_free_dl:.4f}")
        log.info("")

    # --- Setup targets ---
    if args.two_moment:
        missing = [k for k in dc.keys() if dc[k].I is None]
        if missing:
            print(
                f"Error: --two-moment needs I/SIGI columns, but {missing} carry "
                f"only amplitudes. Converting back with F**2 would reintroduce the "
                f"French-Wilson distortion the intensity model exists to avoid.",
                file=sys.stderr,
            )
            return 1

    # Set unconditionally: a non-zero dispersion also drives the difference target's
    # per-reflection weighting, which needs no intensity data.
    mc.set_lambda_twin(args.lambda_twin, refinable=args.refine_lambda_twin)

    state = setup_loss_state(
        dc,
        mc,
        scaler,
        target_weights,
        device,
        similarity_alpha=args.similarity_alpha,
        two_moment=args.two_moment,
        difference_target=args.difference_target,
        difference_config=difference_config_from_args(args),
        twin_law=args.twin_law,
        twin_index=twin_index,
        twin_found=twin_found,
        twin_fraction=args.twin_fraction,
    )
    twin_target = state.targets.get("xray/difference_twin_i") if args.twin_law else None
    if twin_target is not None:
        rf_twin = {"twin_index": twin_index, "twin_fraction": twin_target.twin_fraction}
        warn_twin_free_leakage(dc, twin_index, twin_found)
    if args.refine_twin_fraction:
        _update_twin_fraction(twin_target, rf_twin)

    if enabled(log, logging.INFO):
        log.info("Initial loss breakdown:")
        state.summary()
        log.info("")

    total_rounds = args.n_cycles * len(weight_schedule)
    round_idx = 0

    if args.refine_fractions:
        params = list(itertools.chain(
            model_light.parameters(), mc.fraction_parameters()
        ))
    else:
        params = list(model_light.parameters())
        if args.refine_lambda_twin:
            # fraction_parameters() carries lambda once it is refinable; take only
            # that, since the fractions themselves stay frozen here.
            params.append(mc._lambda_logit)

    fraction_history = []
    if args.refine_fractions:
        fraction_history.append(mixed.fractions[1].detach().cpu().item())

    for cycle in range(args.n_cycles):
        for t_weight in weight_schedule:
            round_idx += 1
            if enabled(log, logging.INFO):
                frac_str = (
                    f", fractions={mixed.fractions.detach().cpu().tolist()}"
                    if args.refine_fractions else ""
                )
                log.info(
                    f"[{round_idx}/{total_rounds}] cycle {cycle + 1}/"
                    f"{args.n_cycles}, diff_weight={t_weight}{frac_str}"
                )

            state.set_weights({difference_key: t_weight})
            optimize_lbfgs(
                state, params,
                max_iter=args.max_iter,
                nsteps=args.n_steps,
                n_clean=args.n_clean,
            )

            # Update solvent masks and re-refine scaler jointly
            scaler.update_solvent()
            scaler.refine_lbfgs_joint()
            if args.refine_twin_fraction:
                _update_twin_fraction(twin_target, rf_twin)

            if enabled(log, logging.INFO):
                rw_d, rf_d = compute_rfactors(dark, data_dark, scaler, **rf_twin)
                rw_l, rf_l = compute_rfactors(mixed, data_light, scaler, **rf_twin)
                log.info(f"  R-factor (dark):  Rwork={rw_d:.4f}, Rfree={rf_d:.4f}")
                log.info(f"  R-factor (light): Rwork={rw_l:.4f}, Rfree={rf_l:.4f}")

            # Reset model caches after no_grad rfactor computation
            # to ensure gradients flow in the next optimisation round.
            model_light.reset_cache()
            model_dark.reset_cache()

            if args.refine_fractions:
                fraction_history.append(mixed.fractions[1].detach().cpu().item())

            if enabled(log, logging.DEBUG):
                state.summary()
                sys.stdout.flush()

    # --- Final statistics ---
    # Computed unconditionally: the deposition metadata and the results MTZ both carry
    # these, so they are not a reporting-only quantity.
    r_work_d, r_free_d = compute_rfactors(dark, data_dark, scaler, **rf_twin)
    r_work_l, r_free_l = compute_rfactors(mixed, data_light, scaler, **rf_twin)
    r_work_dl, r_free_dl = compute_rfactors(dark, data_light, scaler, **rf_twin)

    if args.verbose > 0:
        print()
        print("=" * 72)
        print("Refinement complete")
        print("=" * 72)
        print(f"  Final R-factor (dark  vs dark data):  R_work={r_work_d:.4f}  R_free={r_free_d:.4f}")
        print(f"  Final R-factor (mixed vs light data): R_work={r_work_l:.4f}  R_free={r_free_l:.4f}")
        print(f"  Final R-factor (dark  vs light data): R_work={r_work_dl:.4f}  R_free={r_free_dl:.4f}")
        print(f"  Refined fractions:      {mixed.fractions.detach().cpu().numpy()}")
        print()
        sys.stdout.flush()

    # --- Save outputs ---
    prefix = f"fractions_{round(fractions[0] * 100)}_{round(fractions[1] * 100)}"

    dark_pdb_out = str(outdir / f"{prefix}_dark.pdb")
    light_pdb_out = str(outdir / f"{prefix}_light.pdb")
    diff_mtz_out = str(outdir / f"{prefix}_difference_data.mtz")
    summary_path = str(outdir / f"{prefix}_summary.json")

    no_header = getattr(args, "no_header", False)
    output_format = getattr(args, "output_format", "both")
    dark_meta = light_meta = None

    if not no_header:
        from torchref import __version__
        from torchref.io.metadata import RefinementMetadata

        def _build_metadata(model, data, r_work, r_free):
            """Build RefinementMetadata for a model/data pair."""
            meta = RefinementMetadata(
                program_version=__version__,
                refinement_method="difference-refine",
                r_work=float(r_work), r_free=float(r_free),
                authors=["AUTHOR NAME"],
            )
            meta._set_reflection_statistics(data)

            # B-factor statistics, from the written B column
            bvals = model.to_dataframe()["tempfactor"]
            meta.b_mean_overall = float(bvals.mean())
            meta.b_min = float(bvals.min())
            meta.b_max = float(bvals.max())

            meta._set_atom_counts(model)

            meta._set_geometry_deviations(model)

            # Solvent model from CollectionScaler
            if hasattr(scaler, "solvent") and scaler.solvent is not None:
                sm = scaler.solvent
                meta.solvent_model_ksol = float(sm.k_solvent().detach())
                meta.solvent_model_bsol = sm.b_solvent_equivalent(scaler._s_half_sq)

            # Cell and spacegroup
            if model.cell is not None:
                meta.cell = [float(x) for x in model.cell.data.tolist()]
            if model.spacegroup is not None:
                meta.spacegroup = model.spacegroup.hm

            apply_metadata_args(meta, args)
            return meta

        dark_meta = _build_metadata(model_dark, data_dark, r_work_d, r_free_d)
        light_meta = _build_metadata(model_light, data_light, r_work_l, r_free_l)

    if output_format in ("pdb", "both"):
        model_dark.write_pdb(dark_pdb_out, metadata=dark_meta)
        model_light.write_pdb(light_pdb_out, metadata=light_meta)
    if output_format in ("cif", "both"):
        dark_cif_out = str(outdir / f"{prefix}_dark.cif")
        light_cif_out = str(outdir / f"{prefix}_light.cif")
        model_dark.write_cif(dark_cif_out, metadata=dark_meta)
        model_light.write_cif(light_cif_out, metadata=light_meta)

    # --- Write merged deposition CIF (if no altlocs) ---
    merged_cif_out = str(outdir / f"{prefix}_merged.cif")
    has_altloc_dark = bool((model_dark.ctx.topology.atoms.altloc != " ").any())
    has_altloc_light = bool((model_light.ctx.topology.atoms.altloc != " ").any())

    if not has_altloc_dark and not has_altloc_light:
        import pandas as pd

        from torchref import __version__
        from torchref.io.metadata import RefinementMetadata

        # Scaled, not replaced: an atom's own partial occupancy (a water on a
        # special position) holds within its state.
        w_dark, w_light = mixed.fractions.detach().cpu().tolist()
        dark_df = model_dark.to_dataframe()
        dark_df["altloc"] = "A"
        dark_df["occupancy"] *= w_dark

        light_df = model_light.to_dataframe()
        light_df["altloc"] = "B"
        light_df["occupancy"] *= w_light

        merged_df = pd.concat([dark_df, light_df], ignore_index=True)
        merged_df = merged_df.sort_values(
            ["chainid", "resseq", "icode", "name", "altloc"]
        ).reset_index(drop=True)
        merged_df["serial"] = range(1, len(merged_df) + 1)
        merged_df.attrs["cell"] = model_dark.cell.data.tolist()
        merged_df.attrs["spacegroup"] = (
            model_dark.spacegroup.hm if model_dark.spacegroup else "P 1"
        )

        merged_meta = RefinementMetadata(
            program_version=__version__,
            refinement_method="difference-refine",
            r_work=float(r_work_l),
            r_free=float(r_free_l),
            authors=["AUTHOR NAME"],
        )
        merged_meta._set_reflection_statistics(data_light)
        merged_meta.b_mean_overall = float(merged_df["tempfactor"].mean())
        merged_meta.n_atoms_total = sum(
            int((~m.ctx.topology.atoms.is_hydrogen).sum())
            for m in (model_dark, model_light)
        )

        if hasattr(scaler, "solvent") and scaler.solvent is not None:
            sm = scaler.solvent
            merged_meta.solvent_model_ksol = float(sm.k_solvent().detach())
            merged_meta.solvent_model_bsol = sm.b_solvent_equivalent(scaler._s_half_sq)

        ensemble_note = (
            f"Mixed-state ensemble from TorchRef difference refinement. "
            f"Conformer A (occupancy {w_dark:.2f}): dark/ground state. "
            f"Conformer B (occupancy {w_light:.2f}): light/excited state. "
            f"R-factors: mixed vs light data Rwork={r_work_l:.4f} Rfree={r_free_l:.4f}; "
            f"dark vs dark data Rwork={r_work_d:.4f} Rfree={r_free_d:.4f}."
        )
        merged_meta.title = ensemble_note
        apply_metadata_args(merged_meta, args)

        from torchref.io import cif as cif_io
        cif_io.write_model(
            merged_df, merged_cif_out, metadata=None if no_header else merged_meta
        )

        if args.verbose > 0:
            print(f"  Merged deposition CIF written to {merged_cif_out}")
    else:
        log.warning("Skipping merged CIF: input models contain altlocs")
        merged_cif_out = None

    # --- Write per-dataset structure factor files (MTZ + CIF) ---
    dark_sf_mtz = str(outdir / f"{prefix}_dark-sf.mtz")
    light_sf_mtz = str(outdir / f"{prefix}_light-sf.mtz")
    dark_sf_cif = str(outdir / f"{prefix}_dark-sf.cif")
    light_sf_cif = str(outdir / f"{prefix}_light-sf.cif")

    with torch.no_grad():
        fcalc_dark_full = scaler.forward_mixed(
            dark.models[0](data_dark.hkl), dark.fractions
        )
        fcalc_light_full = scaler.forward_mixed(
            mixed(data_light.hkl), mixed.fractions
        )
    data_dark.write_mtz(dark_sf_mtz, fcalc=fcalc_dark_full)
    data_light.write_mtz(light_sf_mtz, fcalc=fcalc_light_full)

    def _mtz_to_cif(mtz_path, cif_path):
        """Convert MTZ to mmCIF structure factor file via gemmi."""
        import gemmi
        mtz = gemmi.read_mtz_file(mtz_path)
        m2c = gemmi.MtzToCif()
        cif_str = m2c.write_cif_to_string(mtz)
        with open(cif_path, "w") as f:
            f.write(cif_str)

    _mtz_to_cif(dark_sf_mtz, dark_sf_cif)
    _mtz_to_cif(light_sf_mtz, light_sf_cif)

    if args.verbose > 0:
        print(f"  Dark SF written to {dark_sf_mtz}, {dark_sf_cif}")
        print(f"  Light SF written to {light_sf_mtz}, {light_sf_cif}")

    map_diagnostics = write_results_mtz(
        dc,
        model_dark,
        setup_dark_scaler(model_dark, data_dark, device),
        diff_mtz_out,
        mc=mc,
        joint_scaler=scaler,
        all_columns=args.all_columns,
        ded_weight=args.ded_weight,
        difference_config=difference_config_from_args(args),
    )

    # --- JSON summary ---
    summary = {
        "input": {
            "dark_model": args.dark_model,
            "light_model": args.light_model,
            "dark_structure_factor": args.dark_structure_factor,
            "light_structure_factor": args.light_structure_factor,
            "fractions": fractions,
            "cif": args.cif,
            "dmin": args.dmin,
            "dmax": args.dmax,
        },
        "dataset_scaling": dc.scaling_metrics,
        "parameters": {
            "weight_schedule": weight_schedule,
            "n_cycles": args.n_cycles,
            "n_steps": args.n_steps,
            "max_iter": args.max_iter,
            "weights": target_weights,
        },
        "results": {
            "r_factor_dark": dict(
                zip(
                    ["r_work", "r_free"],
                    compute_rfactors(dark, data_dark, scaler, **rf_twin),
                )
            ),
            "r_factor_light": dict(
                zip(
                    ["r_work", "r_free"],
                    compute_rfactors(mixed, data_light, scaler, **rf_twin),
                )
            ),
            "fractions": mixed.fractions.detach().cpu().tolist(),
            "alpha_mean": float(mc.alpha_mean),
            "lambda_twin": float(mc.lambda_twin),
            "twin_law": args.twin_law,
            "twin_fraction": (
                twin_target.twin_fraction if twin_target is not None else None
            ),
            "twin_fraction_refined": bool(args.refine_twin_fraction),
            "sigma_alpha_sq": float(mc.sigma_alpha_sq),
            **map_diagnostics,
        },
        "output_files": {
            "dark_pdb": dark_pdb_out,
            "light_pdb": light_pdb_out,
            "dark_sf_mtz": dark_sf_mtz,
            "dark_sf_cif": dark_sf_cif,
            "light_sf_mtz": light_sf_mtz,
            "light_sf_cif": light_sf_cif,
            "difference_mtz": diff_mtz_out,
            "merged_cif": merged_cif_out,
            "summary": summary_path,
        },
    }

    with open(summary_path, "w") as f:
        json.dump(convert_to_serializable(summary), f, indent=2)

    if args.verbose > 0:
        print("Output files:")
        print(f"  - {dark_pdb_out}")
        print(f"  - {light_pdb_out}")
        if merged_cif_out:
            print(f"  - {merged_cif_out}")
        print(f"  - {dark_sf_mtz} / {dark_sf_cif}")
        print(f"  - {light_sf_mtz} / {light_sf_cif}")
        print(f"  - {diff_mtz_out}")
        print(f"  - {summary_path}")
        print()
    log.info("Done.")

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
