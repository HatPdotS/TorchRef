"""Shared CLI utilities for torchref command-line scripts.

This module provides reusable argument-group builders, device setup,
file validation, format-aware loaders, and other helpers that are
shared across multiple CLI entry points.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

from torchref._logging import get_logger

if TYPE_CHECKING:
    # Annotation-only: importing torch and the models here would slow every --help.
    import torch

    from torchref.io.datasets.reflection_data import ReflectionData
    from torchref.io.metadata import RefinementMetadata
    from torchref.model.model_ft import ModelFT

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Unbuffered output
# ---------------------------------------------------------------------------

def configure_unbuffered_output():
    """Force line-buffered stdout/stderr so progress prints appear immediately."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
    os.environ["PYTHONUNBUFFERED"] = "1"


# ---------------------------------------------------------------------------
# Argparse argument-group builders
# ---------------------------------------------------------------------------

def add_device_arg(parser: argparse.ArgumentParser) -> None:
    """Add ``--device`` argument.

    The default ``auto`` defers to :data:`torchref.config.device`, which
    only selects CUDA when a visible GPU meets this PyTorch build's
    compute-capability requirement *and* has at least ~10 GB VRAM;
    otherwise it falls back to MPS or CPU. Explicit ``cuda`` / ``cpu``
    bypass the auto-selection gates and are pushed back into the global
    config so the rest of TorchRef picks them up.

    Note
    ----
    MPS is reachable only through ``auto``; it is not an accepted value of
    ``--device`` (the choices are ``auto`` / ``cpu`` / ``cuda``).
    """
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help=(
            "Computation device (default: auto; uses CUDA only when a "
            "visible GPU passes the capability + VRAM checks in "
            "torchref.config, else MPS (auto-only) or CPU)"
        ),
    )


def add_verbose_arg(parser: argparse.ArgumentParser) -> None:
    """Add ``-v`` / ``--verbose`` and ``-q`` / ``--quiet``, both setting ``verbose``."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "-v",
        "--verbose",
        type=int,
        default=1,
        choices=[0, 1, 2, 3],
        help="Verbosity level: 0=warnings only, 1=progress, 2=detailed, 3=trace "
        "(default: 1)",
    )
    group.add_argument(
        "-q",
        "--quiet",
        dest="verbose",
        action="store_const",
        const=0,
        help="Quiet: same as -v 0",
    )


def add_log_file_arg(parser: argparse.ArgumentParser) -> None:
    """Add ``--log-file``."""
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        metavar="PATH",
        help="Also write every log message at the chosen verbosity to PATH",
    )


def configure_logging(args: argparse.Namespace) -> None:
    """Route TorchRef logging for this run from ``-v``/``-q`` and ``--log-file``.

    Call right after ``parse_args()``: progress goes to stdout, warnings and errors to
    stderr (:func:`torchref._logging.configure_cli`).
    """
    from torchref._logging import configure_cli

    configure_cli(args.verbose, log_file=getattr(args, "log_file", None))


def add_outdir_arg(
    parser: argparse.ArgumentParser,
    required: bool = True,
    default: Optional[str] = None,
    help: str = "Output directory for refined structure and results",
) -> None:
    """Add ``-o`` / ``--outdir`` argument."""
    parser.add_argument(
        "-o",
        "--outdir",
        required=required,
        type=str,
        default=default,
        help=help,
    )


def add_output_arg(
    parser: argparse.ArgumentParser,
    required: bool = True,
    help: str = "Output file path",
) -> None:
    """Add ``-o`` / ``--output`` argument (for single-file output scripts)."""
    parser.add_argument(
        "-o",
        "--output",
        required=required,
        type=str,
        help=help,
    )


def add_dmin_arg(
    parser: argparse.ArgumentParser,
    help: str = "High-resolution cutoff in Angstroms (default: from data)",
) -> None:
    """Add ``--dmin`` argument."""
    parser.add_argument(
        "--dmin",
        type=float,
        default=None,
        help=help,
    )


def add_dmax_arg(
    parser: argparse.ArgumentParser,
    help: str = "Low-resolution cutoff in Angstroms (default: from data)",
) -> None:
    """Add ``--dmax`` argument."""
    parser.add_argument(
        "--dmax",
        type=float,
        default=None,
        help=help,
    )


def add_resolution_args(parser: argparse.ArgumentParser) -> None:
    """Add both ``--dmin`` and ``--dmax`` arguments."""
    add_dmin_arg(parser)
    add_dmax_arg(parser)


def add_adp_mode_arg(parser: argparse.ArgumentParser) -> None:
    """Add ``--adp-mode`` and ``--anisotropic-selection`` arguments.

    Controls the atomic displacement parameter (ADP) parametrization: isotropic
    per-atom B (default) vs anisotropic 6-component U for a selected atom set.
    """
    parser.add_argument(
        "--adp-mode",
        type=str,
        default="isotropic",
        choices=["isotropic", "anisotropic", "field", "field_aniso", "preserve"],
        help="ADP parametrization: 'isotropic' (default) refines a per-atom "
        "B-factor; 'anisotropic' refines a 6-component U tensor for the atoms "
        "given by --anisotropic-selection. The model is converted between "
        "representations and the output PDB/mmCIF follows the convention "
        "(ANISOU only for anisotropic atoms). 'field' and 'field_aniso' replace "
        "the per-atom parameters with a node field, whose size is set from the "
        "data rather than the atom count (--reflections-per-adp-parameter). "
        "'preserve' leaves the input file's own ADPs untouched.",
    )
    parser.add_argument(
        "--adp-mode-set",
        type=str,
        default=None,
        choices=["constant", "rigid", "rigid_dilation", "affine"],
        help="Displacement-mode set for --adp-mode field_aniso. Each node carries "
        "the covariance of these modes, so its ADP varies across the region it "
        "serves: 'constant' is one U per node, 'rigid' is TLS, 'rigid_dilation' "
        "adds uniform breathing, 'affine' adds shear and extension.",
    )
    parser.add_argument(
        "--reflections-per-adp-parameter",
        type=float,
        default=7.0,
        metavar="R",
        help="Work reflections per ADP parameter a node field is sized to hold "
        "(--adp-mode field/field_aniso). Default 7. Node count follows from the "
        "data rather than the atom count, and both directions from 7 measured "
        "worse. Ignored by the per-atom modes.",
    )
    parser.add_argument(
        "--adp-nodes",
        type=int,
        default=None,
        metavar="N",
        help="Explicit node count for a field ADP mode, bypassing "
        "--reflections-per-adp-parameter.",
    )
    parser.add_argument(
        "--anisotropic-selection",
        type=str,
        default=None,
        metavar="SELECTION",
        help="Phenix-style atom selection refined anisotropically when "
        "--adp-mode anisotropic (e.g. 'chain A', 'not resname HOH'). Default: "
        "'not resname HOH and not element H' (all non-water heavy atoms).",
    )


def add_wavelength_arg(parser: argparse.ArgumentParser) -> None:
    """Add ``--wavelength`` argument (Angstroms; unset or 0 means no anomalous)."""
    parser.add_argument(
        "--wavelength",
        type=float,
        default=None,
        help="X-ray wavelength of the data in Angstroms. Given, the model includes "
        "anomalous (f'/f'') scattering and F(+)/F(-) columns are read as Bijvoet "
        "pairs. Default: no anomalous scattering and a Friedel-merged read, which "
        "0 also selects.",
    )


def add_column_args(parser: argparse.ArgumentParser) -> None:
    """Add ``-csf`` and ``-csig`` column-selection arguments."""
    parser.add_argument(
        "-csf",
        "--column-structure-factor",
        type=str,
        default=None,
        metavar="COL",
        help="Column name for observed amplitudes or intensities in the "
             "structure factor file (default: auto-detect)",
    )
    parser.add_argument(
        "-csig",
        "--column-sigma",
        type=str,
        default=None,
        metavar="COL",
        help="Column name for amplitude/intensity sigmas in the structure "
             "factor file (default: auto-detect)",
    )


def add_dual_column_args(parser: argparse.ArgumentParser) -> None:
    """Add dark/light-specific column-selection arguments.

    Adds ``-csf-dark``, ``-csf-light``, ``-csig-dark`` and ``-csig-light``
    for per-dataset column overrides.
    """
    for side in ("dark", "light"):
        parser.add_argument(
            f"-csf-{side}",
            f"--column-structure-factor-{side}",
            type=str,
            default=None,
            metavar="COL",
            help=f"Column name for amplitudes/intensities in the {side} "
                 f"structure factor file (default: auto-detect)",
        )
        parser.add_argument(
            f"-csig-{side}",
            f"--column-sigma-{side}",
            type=str,
            default=None,
            metavar="COL",
            help=f"Column name for sigmas in the {side} structure factor "
                 f"file (default: auto-detect)",
        )


def add_cif_arg(
    parser: argparse.ArgumentParser,
    nargs: str = "+",
    help: str = "CIF restraint dictionary files for non-standard ligands",
) -> None:
    """Add ``--cif`` argument for restraints."""
    parser.add_argument(
        "--cif",
        type=str,
        nargs=nargs,
        default=None,
        help=help,
    )


def add_single_model_args(parser: argparse.ArgumentParser) -> None:
    """Add the standard single-model input arguments.

    Creates an *Input files* argument group with ``-m``/``--model``,
    ``-sf``/``--structure-factor``, ``--cif`` and a *Column selection*
    group with ``-csf``/``--column-structure-factor``,
    ``-csig``/``--column-sigma``.
    """
    inp = parser.add_argument_group("Input files")
    inp.add_argument(
        "-m",
        "--model",
        required=True,
        type=str,
        help="Input model file (PDB or CIF format)",
    )
    inp.add_argument(
        "-sf",
        "--structure-factor",
        required=True,
        type=str,
        help="Input structure factor file (MTZ or CIF format)",
    )
    add_cif_arg(inp, nargs=None,
                help="CIF restraints dictionary (auto-detected if not provided)")

    col = parser.add_argument_group("Column selection")
    add_column_args(col)


def _light_fraction(value: str) -> float:
    """Parse ``--fraction``, refusing values outside ``0 < f <= 1``.

    1.0 is the pure light state; 0 would leave no light model to extrapolate to,
    and the population parametrisation clamps anything outside the range silently.
    """
    fraction = float(value)
    if not 0.0 < fraction <= 1.0:
        raise argparse.ArgumentTypeError(f"must satisfy 0 < fraction <= 1, got {value}")
    return fraction


def add_dual_model_args(
    parser: argparse.ArgumentParser,
    fraction_required: bool = True,
    fraction_default: Optional[float] = None,
    light_model_required: bool = True,
) -> None:
    """Add the standard dual-model (dark/light) input arguments.

    Creates an *Input files* argument group with ``-dm``/``--dark-model``,
    ``-lm``/``--light-model``, ``-dsf``/``--dark-structure-factor``,
    ``-lsf``/``--light-structure-factor``, ``--fraction``, ``--cif``
    and a *Column selection* group with per-side column flags.

    ``light_model_required=False`` makes ``-lm`` optional, for tools that can do
    something useful with the dark model alone -- a weighted difference map needs only
    the dark state's phases. Refinement cannot: it refines the light model. ``-lm`` and
    ``--fraction`` then sit in their own *optional* group, so ``--help`` says so.
    """
    inp = parser.add_argument_group("Input files")
    inp.add_argument(
        "-dm",
        "--dark-model",
        required=True,
        type=str,
        help="Dark / reference state model file (PDB or CIF)",
    )
    light = inp if light_model_required else parser.add_argument_group(
        "Light-state model (optional)",
        "Without these only the difference map, on the dark model's phases, is\n"
        "written; with them the light-model and extrapolated maps are added.",
    )
    light.add_argument(
        "-lm",
        "--light-model",
        required=light_model_required,
        type=str,
        help="Light / triggered state model file (PDB or CIF)",
    )
    inp.add_argument(
        "-dsf",
        "--dark-structure-factor",
        required=True,
        type=str,
        help="Dark / reference state structure factor file (MTZ or CIF)",
    )
    inp.add_argument(
        "-lsf",
        "--light-structure-factor",
        required=True,
        type=str,
        help="Light / triggered state structure factor file (MTZ or CIF)",
    )
    frac_kwargs = {
        "type": _light_fraction,
        "help": "Occupancy fraction of the light/excited state, 0 < fraction <= 1 "
                "(e.g. 0.37). Dark fraction is computed as 1 - fraction.",
    }
    if fraction_required:
        frac_kwargs["required"] = True
    else:
        frac_kwargs["default"] = fraction_default
    light.add_argument("--fraction", **frac_kwargs)
    add_cif_arg(inp)

    col = parser.add_argument_group("Column selection")
    add_dual_column_args(col)


def add_all_columns_arg(parser: argparse.ArgumentParser) -> None:
    """Add ``--all-columns`` for the difference MTZ writer.

    Off by default so the output file holds the maps a reader wants and can identify.
    The gated columns -- the model-phased difference and the intensity block -- are
    useful once you know which is which and misleading before then.
    """
    parser.add_argument(
        "--all-columns", action="store_true", default=False,
        help="Also write the model-phased difference and diagnostic columns, beyond "
             "the default difference and extrapolated maps (needs a light model).",
    )


def _sigma_scale_arg(value: str) -> float | None:
    """``--difference-sigma-scale``: ``fit`` (``None``) or a scale within bounds."""
    from torchref.cli._choices import SIGMA_SCALE_BOUNDS

    if value.strip().lower() == "fit":
        return None
    lo, hi = SIGMA_SCALE_BOUNDS
    if not lo <= float(value) <= hi:
        raise argparse.ArgumentTypeError(f"must lie in {lo}..{hi}, got {value}")
    return float(value)


def add_ded_weight_args(parser: argparse.ArgumentParser) -> None:
    """Add ``--ded-weight``, ``--difference-gamma`` and ``--difference-sigma-scale``
    for the difference-map writers.

    Every registered scheme's weight is written to the difference MTZ regardless; the
    choice here decides which one the headline products (``DELFWT``, validate-ded
    correlations, model-phased difference columns) carry.
    """
    from torchref.cli._choices import DED_WEIGHT_SCHEMES, DEFAULT_DED_WEIGHT_SCHEME

    parser.add_argument(
        "--ded-weight",
        choices=list(DED_WEIGHT_SCHEMES),
        default=DEFAULT_DED_WEIGHT_SCHEME,
        help="Per-reflection weight for difference coefficients: 'q' is the "
        "q-weight, a Wiener weight from a shell-free fit of the expected difference "
        "power that down-weights noisy reflections to no less than a tenth, "
        "'inverse_variance' is 1/sigma^2, 'none' is flat (default: "
        f"{DEFAULT_DED_WEIGHT_SCHEME}). All weights are written as columns.",
    )
    parser.add_argument(
        "--difference-gamma",
        type=float,
        default=None,
        metavar="GAMMA",
        help="Fix the dark-amplitude exponent of the difference power law in [-1, 3] "
        "instead of fitting it; used by the q-weight on amplitude data and by the "
        "difference_sd target (default: fitted, or 0 on intensity data).",
    )
    parser.add_argument(
        "--difference-sigma-scale",
        type=_sigma_scale_arg,
        default=1.0,
        metavar="K|fit",
        help="Scale on the reported sigmas in the q-weight and extrapolation SNR: a "
        "number multiplies them (e.g. 1.5 for sigmas known to be 1.5x too small), "
        "'fit' estimates it from the differences, which reads noise as signal when the "
        "sigmas' calibration changes with resolution, as it does for French-Wilson and "
        "other posterior amplitudes (default: 1, the sigmas as reported).",
    )


def intensity_difference(data_dark, data_light, mask=None):
    """``(I_light - I_dark, sigma)`` on the shared scale, or ``(None, None)``.

    Parameters
    ----------
    data_dark, data_light : ReflectionData
        Datasets on one HKL list, already inter-scaled.
    mask : torch.Tensor, optional
        Boolean selection applied to both.

    Returns
    -------
    tuple of torch.Tensor or None
        ``(None, None)`` when either dataset carries no intensities, so callers fall
        back to the amplitude differences.
    """
    try:
        I_dark, sig_dark = data_dark.get_corrected_intensities()
        I_light, sig_light = data_light.get_corrected_intensities()
    except ValueError:
        return None, None
    if I_dark is None or I_light is None or sig_dark is None or sig_light is None:
        return None, None
    if mask is not None:
        I_dark, sig_dark = I_dark[mask], sig_dark[mask]
        I_light, sig_light = I_light[mask], sig_light[mask]
    return I_light - I_dark, (sig_dark**2 + sig_light**2).sqrt()


def difference_config_from_args(args: argparse.Namespace):
    """The :class:`~torchref.refinement.model_error_estimation.difference_power.
    DifferencePowerConfig` selected by ``--difference-gamma`` and
    ``--difference-sigma-scale``."""
    from torchref.refinement.model_error_estimation.difference_power import (
        DifferencePowerConfig,
    )

    return DifferencePowerConfig(
        gamma=getattr(args, "difference_gamma", None),
        sigma_scale=getattr(args, "difference_sigma_scale", 1.0),
    )


def add_output_format_args(parser: argparse.ArgumentParser) -> None:
    """Add ``--output-format`` argument for coordinate file format."""
    parser.add_argument(
        "--output-format",
        type=str,
        default="both",
        choices=["pdb", "cif", "both"],
        help="Output coordinate file format (default: both PDB and mmCIF)",
    )


def add_metadata_args(parser: argparse.ArgumentParser) -> None:
    """Add metadata-related CLI arguments for deposition headers."""
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Title for the output file header",
    )
    parser.add_argument(
        "--authors",
        type=str,
        nargs="+",
        default=None,
        help="Author names for the output file header",
    )
    parser.add_argument(
        "--output-remarks",
        type=str,
        default=None,
        help="Free-text note for the output header (REMARK 3 OTHER REFINEMENT "
        "REMARKS / _refine.details). Nothing is written here unless you ask "
        "for it",
    )
    parser.add_argument(
        "--no-header",
        action="store_true",
        default=False,
        help="Suppress metadata headers in output files",
    )


def apply_metadata_args(
    metadata: "RefinementMetadata", args: argparse.Namespace
) -> None:
    """Apply the ``--title``, ``--authors`` and ``--output-remarks`` overrides.

    Parameters
    ----------
    metadata : RefinementMetadata
        Header to update in place; a field whose flag was not given keeps its value.
    args : argparse.Namespace
        Parsed arguments of a parser built with :func:`add_metadata_args`.
    """
    if getattr(args, "title", None):
        metadata.title = args.title
    if getattr(args, "authors", None):
        metadata.authors = args.authors
    if getattr(args, "output_remarks", None):
        metadata.output_remarks = args.output_remarks


def add_general_args(parser: argparse.ArgumentParser) -> None:
    """Add a *General* group: ``--device``, ``-v``/``-q`` and ``--log-file``."""
    gen = parser.add_argument_group("General")
    add_device_arg(gen)
    add_verbose_arg(gen)
    add_log_file_arg(gen)


def add_n_cycles_arg(
    parser: argparse.ArgumentParser, default: int = 5
) -> None:
    """Add ``-n`` / ``--n-cycles`` argument."""
    parser.add_argument(
        "-n",
        "--n-cycles",
        type=int,
        default=default,
        help=f"Number of refinement macro cycles (default: {default})",
    )


def add_weights_arg(
    parser: argparse.ArgumentParser,
    default_weights: Optional[dict] = None,
) -> None:
    """Add ``--weights`` argument (JSON string or file path)."""
    help_text = (
        "Target weights as a JSON string or path to a JSON file. Keys may be a "
        "group ('geometry') or a component ('geometry/bond'). Weights are "
        "hierarchical and MULTIPLICATIVE: a target's effective weight is the "
        "product of its group and component weights (e.g. 'geometry/bond' is "
        "weight[geometry] * weight[geometry/bond]), so 'geometry/ramachandran': 0 "
        "disables only that term while the rest of 'geometry' keeps its weight. "
        "Only the keys you supply override the defaults."
    )
    if default_weights is not None:
        help_text += f"  Defaults: {json.dumps(default_weights, indent=None)}"
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help=help_text,
    )


# ---------------------------------------------------------------------------
# Device setup
# ---------------------------------------------------------------------------

def add_twin_args(parser: argparse.ArgumentParser) -> None:
    """Add the two-domain twinning options shared by the refinement CLIs."""
    twin = parser.add_argument_group("Crystallographic twinning")
    twin.add_argument(
        "--twin-law",
        default=None,
        help="Reciprocal-space law of a two-domain twin, e.g. '-h,-k,l'. The scaler then "
        "predicts (1-a) I(h) + a I(Th) for every loss, R-factor and the scale fit, and "
        "reflections whose mate is unmeasured are masked. The x-ray mode must support "
        "twinning; without --xray-mode it becomes the twinned ML row.",
    )
    twin.add_argument(
        "--twin-fraction",
        type=float,
        default=0.0,
        help="Twin fraction a in [0, 0.5]; the start value with --refine-twin-fraction. "
        "Default 0.",
    )
    twin.add_argument(
        "--refine-twin-fraction",
        action="store_true",
        help="Estimate the twin fraction after the first scale fit and at every scale "
        "refresh, from absolute intensities with a free scale and offset per shell -- "
        "not by gradient, which model error biases toward 0.5.",
    )
    twin.add_argument(
        "--keep-free-set",
        action="store_true",
        help="Keep the input free set where it splits twin mates. By default a work "
        "reflection whose mate is free moves to the free set; otherwise R-free is "
        "optimistic under twinning.",
    )


def twin_law_argv(argv: Optional[List[str]] = None) -> List[str]:
    """``argv`` (default ``sys.argv[1:]``) with ``--twin-law LAW`` joined as
    ``--twin-law=LAW``.

    argparse takes a value starting with ``-`` (``-h,-k,l``) for an option and stops with
    "expected one argument"; about half of the common twin laws start with one.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    out = []
    while argv:
        tok = argv.pop(0)
        out.append(f"--twin-law={argv.pop(0)}" if tok == "--twin-law" and argv else tok)
    return out


def twin_args_error(args: argparse.Namespace, supports_twinning: bool) -> Optional[str]:
    """The message for inconsistent twinning options, or None if they are usable."""
    if args.twin_law is None:
        if args.twin_fraction or args.refine_twin_fraction or args.keep_free_set:
            return "--twin-fraction/--refine-twin-fraction/--keep-free-set need --twin-law."
        return None
    if not 0.0 <= args.twin_fraction <= 0.5:
        return f"--twin-fraction must lie in [0, 0.5] (got {args.twin_fraction})."
    if not supports_twinning:
        return (
            "the selected x-ray target cannot be twinned: its likelihood describes one "
            "untwinned structure factor."
        )
    return None


def parse_device_str(device_str: str) -> "torch.device":
    """Parse the ``--device`` CLI argument into a :class:`torch.device`.

    ``"auto"`` returns the package default resolved at import time by
    :data:`torchref.config.device` (cuda -> mps -> cpu, with capability and
    VRAM checks). Explicit values are pushed back into the global config so
    every TorchRef component picks up the user's CLI choice; if the request
    cannot be satisfied (e.g. ``cuda`` on a CPU-only host) we warn and fall
    back to CPU rather than crashing the run.
    """
    from torchref.config import device as device_config, get_default_device

    if device_str == "auto":
        return get_default_device()

    try:
        device_config.current = device_str
    except (RuntimeError, ValueError) as exc:
        log.warning(f"{exc} Falling back to CPU.")
        device_config.current = "cpu"
    return device_config.current


# ---------------------------------------------------------------------------
# File validation
# ---------------------------------------------------------------------------

def validate_files(
    path_label_pairs: List[Tuple[str, str]],
    exit_on_error: bool = False,
) -> int:
    """Check that all specified files exist.

    Parameters
    ----------
    path_label_pairs : list of (path, label)
        Each item is ``(file_path, human_label)`` to check.
    exit_on_error : bool
        If *True*, call ``sys.exit(1)`` on the first missing file.
        Otherwise return 1.

    Returns
    -------
    int
        0 if all files exist, 1 on the first missing file.
    """
    for path, label in path_label_pairs:
        if not Path(path).exists():
            print(f"Error: {label} file not found: {path}", file=sys.stderr)
            if exit_on_error:
                sys.exit(1)
            return 1
    return 0


def validate_cif_files(cif_paths: Optional[List[str]]) -> int:
    """Check that all CIF restraint files exist.

    Returns 0 if all exist (or *cif_paths* is ``None``), 1 otherwise.
    """
    if not cif_paths:
        return 0
    for cif_path in cif_paths:
        if not Path(cif_path).exists():
            print(
                f"Error: --cif file not found: {cif_path}",
                file=sys.stderr,
            )
            return 1
    return 0


# ---------------------------------------------------------------------------
# Column names
# ---------------------------------------------------------------------------

def build_column_names(
    structure_factor: str,
    column_structure_factor: Optional[str] = None,
    column_sigma: Optional[str] = None,
    flag_suffix: str = "",
) -> Optional[Dict[str, str]]:
    """Build a ``column_names`` dict from ``-csf`` and ``-csig`` args.

    Parameters
    ----------
    structure_factor : str
        Path of the structure-factor file the columns are read from.
    column_structure_factor, column_sigma : str, optional
        The ``-csf`` and ``-csig`` values.
    flag_suffix : str, optional
        Completes the flag names in the error message, e.g. ``"-dark"``.

    Returns
    -------
    dict or None
        ``None`` when neither column is given (auto-detect). The keys
        (``"F"``, ``"SIGF"``) are those :class:`~torchref.io.mtz.MTZReader`
        takes; it reads an intensity column (MTZ type J or K) named here as
        ``"I"``/``"SIGI"``.

    Raises
    ------
    SystemExit
        If a column is given for an SF-mmCIF (``.cif``) file, whose reader takes
        no column choice and would ignore it.
    """
    if column_structure_factor is None and column_sigma is None:
        return None
    if Path(structure_factor).suffix.lower() == ".cif":
        sys.exit(
            f"Error: -csf{flag_suffix}/-csig{flag_suffix} name MTZ columns, but "
            f"{structure_factor} is SF-mmCIF, whose reader takes no column choice."
        )
    column_names: Dict[str, str] = {}
    if column_structure_factor is not None:
        column_names["F"] = column_structure_factor
    if column_sigma is not None:
        column_names["SIGF"] = column_sigma
    return column_names


def build_dual_column_names(
    args,
) -> Tuple[Optional[Dict[str, str]], Optional[Dict[str, str]]]:
    """Build column_names dicts for dark and light datasets.

    Reads the per-side flags (``-csf-dark``, ``-csf-light``, etc.)
    and structure-factor files from the parsed *args* namespace; see
    :func:`build_column_names`, which exits on columns named for SF-mmCIF.

    Returns
    -------
    column_names_dark, column_names_light : dict or None
        Column name overrides for each dataset, or ``None`` for
        auto-detection.
    """
    col_dark = build_column_names(
        args.dark_structure_factor,
        args.column_structure_factor_dark,
        args.column_sigma_dark,
        "-dark",
    )
    col_light = build_column_names(
        args.light_structure_factor,
        args.column_structure_factor_light,
        args.column_sigma_light,
        "-light",
    )
    return col_dark, col_light


# ---------------------------------------------------------------------------
# Weights parsing
# ---------------------------------------------------------------------------

def parse_weights(weights_arg: Optional[str]) -> Tuple[dict, Optional[str]]:
    """Parse the ``--weights`` argument (JSON string or file path).

    Parameters
    ----------
    weights_arg : str or None
        The raw ``args.weights`` value.

    Returns
    -------
    weights : dict
        The resulting weights dictionary.
    error : str or None
        An error message if parsing failed, otherwise ``None``.
    """
    weights = {}
    if weights_arg is None:
        return weights, None

    # JSON first: a long inline dict is not a valid path, and probing it as one
    # raises OSError (file name too long).
    try:
        user_weights = json.loads(weights_arg)
    except json.JSONDecodeError:
        try:
            with open(weights_arg) as f:
                user_weights = json.load(f)
        except OSError as e:
            return weights, f"--weights is neither JSON nor a readable file: {e}"
        except ValueError as e:
            return weights, f"Invalid JSON for --weights: {e}"
    if not isinstance(user_weights, dict):
        return weights, "--weights must be a JSON dictionary"
    weights.update(user_weights)
    return weights, None


# ---------------------------------------------------------------------------
# Format-aware loaders
# ---------------------------------------------------------------------------

def load_model(
    path: str,
    max_res: Optional[float] = None,
    device: Union[str, "torch.device", None] = None,
    cif: Optional[Union[str, List[str]]] = None,
    hydrogens: str = "keep",
    hydrogen_mode: str = "atoms",
    hydrogens_in_xray: bool = True,
) -> "ModelFT":
    """Load a model from PDB or CIF, auto-detected by file extension.

    Parameters
    ----------
    path : str
        Path to a ``.pdb`` or ``.cif`` / ``.mmcif`` file.
    max_res : float, optional
        Resolution limit for FFT grid setup.
    device : str or torch.device
        Target device.
    cif : str or list of str, optional
        CIF restraint file(s), registered on the model before it loads so that hydrogen
        generation and the restraints read the same dictionary.
    hydrogens : {"keep", "add", "strip"}, optional
        What loading does with the file's hydrogens. Default ``"keep"``.
    hydrogen_mode : {"atoms", "riding"}, optional
        Hydrogens as refinable atoms or riding on their parents. Default ``"atoms"``.
    hydrogens_in_xray : bool, optional
        Whether hydrogens contribute to the structure factors. Default True.

    Returns
    -------
    ModelFT
    """
    from torchref import ModelFT
    from torchref.config import normalize_device

    device = normalize_device(device)
    model = ModelFT(
        max_res=max_res,
        device=device,
        cif_path=cif,
        hydrogens=hydrogens,
        hydrogen_mode=hydrogen_mode,
        hydrogens_in_xray=hydrogens_in_xray,
    )
    suffix = Path(path).suffix.lower()
    if suffix in (".cif", ".mmcif"):
        model.load_cif(path)
    else:
        model.load_pdb(path)
    return model


def load_reflection_data(
    path: str,
    device: Union[str, "torch.device", None] = None,
    column_names: Optional[Dict[str, str]] = None,
) -> "ReflectionData":
    """Load reflection data from MTZ or CIF, auto-detected by extension.

    Parameters
    ----------
    path : str
        Path to a ``.mtz`` or ``.cif`` file.
    device : str or torch.device
        Target device.
    column_names : dict, optional
        Column name overrides (``"F"``, ``"SIGF"``, ``"I"``, ``"SIGI"``); MTZ only.

    Returns
    -------
    ReflectionData
    """
    from torchref import ReflectionData
    from torchref.config import normalize_device

    device = normalize_device(device)
    data = ReflectionData(device=str(device))
    suffix = Path(path).suffix.lower()
    if suffix in (".cif",):
        data.load_cif(path)
    else:
        data.load_mtz(path, column_names=column_names)
    return data


# ---------------------------------------------------------------------------
# Timing registration
# ---------------------------------------------------------------------------

def register_timing():
    """Register torchref timing hooks (call after parse_args)."""
    from torchref.utils.timing import register_timing as _register
    _register()


# ---------------------------------------------------------------------------
# Metadata + output format helpers
# ---------------------------------------------------------------------------


def write_model_files(model, stem, output_format, metadata=None) -> dict:
    """Write ``model`` to ``<stem>.pdb`` and/or ``<stem>.cif``.

    A model the PDB format cannot hold (``ValueError`` from ``write_pdb``, e.g. a
    chain name longer than two characters) is written as mmCIF, whatever was asked
    for, with a warning: the refinement behind it is done and must not be lost.

    Parameters
    ----------
    model : Model
        Model to write.
    stem : Path
        Output path without its suffix.
    output_format : {"pdb", "cif", "both"}
        Requested format(s).
    metadata : RefinementMetadata, optional
        Header; none is written when None.

    Returns
    -------
    dict
        ``"pdb"`` and ``"cif"`` mapped to the path written, or None.
    """
    written = {"pdb": None, "cif": None}
    if output_format in ("pdb", "both"):
        path = stem.with_name(stem.name + ".pdb")
        try:
            model.write_pdb(str(path), metadata=metadata)
            written["pdb"] = path
        except ValueError as error:
            log.warning(f"{path.name} not written: {error}")
            output_format = "cif"
    if output_format in ("cif", "both"):
        written["cif"] = stem.with_name(stem.name + ".cif")
        model.write_cif(str(written["cif"]), metadata=metadata)
    return written


def write_refinement_outputs(
    refinement,
    outdir: Path,
    args,
) -> dict:
    """Write refined structure in the requested format(s) with metadata.

    Parameters
    ----------
    refinement : Refinement
        Completed refinement object.
    outdir : Path
        Output directory.
    args : argparse.Namespace
        Parsed CLI arguments (expects ``output_format``, ``title``,
        ``authors``, ``no_header``, ``verbose``).

    Returns
    -------
    dict
        Dictionary with keys ``"pdb"``, ``"cif"`` mapping to output paths
        (or None if not written).
    """
    output_format = getattr(args, "output_format", "both")
    no_header = getattr(args, "no_header", False)

    # Collect metadata
    metadata = None
    if not no_header:
        metadata = refinement.collect_deposition_metadata()
        apply_metadata_args(metadata, args)

        # What was minimised and how. These live on the CLI namespace rather
        # than on the refinement, which is why from_refinement cannot fill them.
        xray_mode = getattr(args, "xray_mode", None)
        if xray_mode:
            # Name the family as well as the registry key. "ML" alone is
            # cryptic in a deposited header, and the family follows from the
            # key's prefix, so there is no lookup table here to drift out of
            # step with XRAY_TARGETS.
            key = str(xray_mode).upper()
            if key.startswith(("ML", "NLL")):
                metadata.target_function = f"MAXIMUM LIKELIHOOD ({key})"
            elif key.startswith("LS"):
                metadata.target_function = f"LEAST SQUARES ({key})"
            else:
                metadata.target_function = key
        optimizer_parts = []
        n_cycles = getattr(args, "n_cycles", None)
        if n_cycles:
            optimizer_parts.append(
                f"{n_cycles} MACROCYCLE" + ("S" if n_cycles != 1 else "")
            )
        mode = getattr(args, "mode", None)
        if mode:
            optimizer_parts.append(str(mode).upper())
        adp_mode = getattr(args, "adp_mode", None)
        if adp_mode:
            optimizer_parts.append(f"{str(adp_mode).upper()} ADP")
        # The scale target changes the R-factors this very header reports, so a
        # run cannot be attributed without it (see the note beside it in the
        # refinement_history.json parameters block).
        scale_target = getattr(args, "scale_target", None)
        if scale_target:
            optimizer_parts.append(f"SCALE TARGET {str(scale_target).upper()}")
        if optimizer_parts:
            metadata.optimizer = ", ".join(optimizer_parts)

    # The model's writers, not refinement.write_out_pdb: that one collects a header
    # when given None, and None here is --no-header.
    outputs = write_model_files(
        refinement.model, outdir / "refined", output_format, metadata
    )
    if getattr(args, "verbose", 1) > 0:
        for label, path in (("PDB", outputs["pdb"]), ("mmCIF", outputs["cif"])):
            if path is not None:
                print(f"  Refined structure ({label}): {path}")
        sys.stdout.flush()

    return outputs
