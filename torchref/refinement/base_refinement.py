"""
Base class for crystallographic refinement.
"""

import logging
import os
from typing import Any, Dict, Optional

import torch
from torch.nn import Module as nnModule

from torchref._logging import TRACE, enabled, get_logger
from torchref.config import get_debug_checks, get_int_dtype
from torchref.io import ReflectionData
from torchref.model.context import atom_set
from torchref.model.model_ft import ModelFT
from torchref.refinement.logger import Logger
from torchref.refinement.loss_state import LossState
from torchref.refinement.targets.adp.scaler_log_scale import (
    ScalerLogScaleTrendTarget,
)
from torchref.refinement.targets.adp.scaler_u import ScalerURegularizationTarget
from torchref.refinement.targets.combined import (
    TotalADPTarget,
    TotalGeometryTarget,
)

# Target system imports
from torchref.refinement.model_error_estimation.sigma_a import SHRINK_ENABLED, SIGMA_A_MAX
from torchref.refinement.targets.xray import create_xray_target
from torchref.refinement.weighting import ManualWeighting
from torchref.scaling.scaler import Scaler
from torchref.scaling.scaler_base import DEFAULT_SCALE_TARGET
from torchref.utils.caching import IdentityKey
from torchref.utils.debug_utils import DebugMixin
from torchref.utils.device_mixin import DeviceMixin
from torchref.utils.device_resolution import resolve_device
from torchref.utils.stats import (
    VERBOSITY_DEBUG,
    VERBOSITY_DETAILED,
    VERBOSITY_ESSENTIAL,
    VERBOSITY_STANDARD,
)

log = get_logger(__name__)


def _stats_tier() -> int:
    """The stats-table verbosity matching the ``torchref.refinement`` log level."""
    refinement_log = logging.getLogger("torchref.refinement")
    if enabled(refinement_log, TRACE):
        return VERBOSITY_DEBUG
    if enabled(refinement_log, logging.DEBUG):
        return VERBOSITY_DETAILED
    if enabled(refinement_log, logging.INFO):
        return VERBOSITY_STANDARD
    return VERBOSITY_ESSENTIAL

#: Default LossState weights, balancing the data term against the priors with the
#: x-ray data term as the reference (xray=1). Weights are hierarchical and
#: MULTIPLICATIVE: a target's effective weight is the product of its path levels
#: (e.g. geometry/ramachandran = weight[geometry] * weight[geometry/ramachandran];
#: see LossState.get_effective_weight), so a component key scales *within* its
#: group. Calibrated on the AlphaFold-start benchmark against geometry/ADP RMSZ.
#:
#: geometry/ramachandran=0 DISABLES the Ramachandran restraint by default (0.2 * 0
#: = 0, so aggregate() skips it). Set it back to a positive value via --weights to
#: re-enable.
DEFAULT_GROUP_WEIGHTS = {
    "xray": 1.0,
    "geometry": 0.2,
    "geometry/ramachandran": 0.0,
    "adp": 0.02,
    # Sub-weight on the SIGD distribution prior. Weights multiply down the path
    # (see LossState.get_effective_weight), so this scales adp/sigd alone: it is a
    # per-atom sum, whereas adp/simu and adp/locality already sum over pairs and
    # neighbours. 1.0 leaves it at the group weight.
    "adp/sigd": 1.0,
    # Load balancing for the node-field ADP representation. Sub-weight on the adp
    # group, and inert on the per-atom path, so it only acts in field mode. Set
    # above the group weight because it is a barrier against a degenerate direction
    # rather than a prior competing with the data.
    "adp/node_load": 10.0,
    # Magnitude prior on the node values. Off pending its own measurement: the load
    # barrier acts only on the weights, so this is what actually bounds an extreme
    # node B, but it has not been screened yet. Same convention as
    # 'geometry/ramachandran'.
    "adp/node_smoothness": 0.0,
}

#: Work reflections per ADP parameter that :meth:`Refinement.set_adp_representation`
#: targets when sizing a field. PDB-REDO holds ~7 across its whole resolution range and
#: switches model form to stay there; measured on 179 of their entries, 7 is also where
#: a node field peaks, and both directions from it are worse.
DEFAULT_REFLECTIONS_PER_ADP_PARAMETER = 7.0


class Refinement(DeviceMixin, DebugMixin, nnModule):
    """
    Refinement class to handle the overall crystallographic refinement process.

    Built from file paths::

        refinement = Refinement(data_file='data.mtz', pdb='model.pdb')

    A :meth:`save_state` checkpoint is restored by building from the same files and
    calling :meth:`load_state`. Constructor parameters are documented on
    :meth:`__init__`.

    Attributes
    ----------
    device : torch.device
        Computation device.
    reflection_data : ReflectionData
        Reflection data container.
    model : ModelFT
        Structure factor model (includes lazy restraints via model.restraints).
    scaler : Scaler
        Scale factor calculator.
    weighting : BaseWeighting
        Loss weighting scheme holding the data/prior group weights. Defaults to
        ``ManualWeighting(DEFAULT_GROUP_WEIGHTS)``; reassign to change the scheme.
    """

    def __init__(
        self,
        data_file: str | os.PathLike | None = None,
        pdb: str | os.PathLike | None = None,
        cif=None,
        max_res: float = None,
        device: Optional[torch.device] = None,
        nbins: int = 10,
        n_iso_coeff: int = 6,
        column_names: Optional[Dict[str, str]] = None,
        wavelength: Optional[float] = None,
        anomalous_threshold: float = 0.5,
        french_wilson: bool = True,
        anomalous: Optional[bool] = None,
        adp_mode: str = "isotropic",
        adp_mode_set: str = None,
        n_nodes: int = None,
        reflections_per_adp_parameter: float = DEFAULT_REFLECTIONS_PER_ADP_PARAMETER,
        xray_mode: str = "ml",
        sigma_a_max: float = SIGMA_A_MAX,
        shrink: bool = SHRINK_ENABLED,
        scale_target: str = DEFAULT_SCALE_TARGET,
        aniso_selection: Optional[str] = None,
        hydrogens: str = "keep",
        hydrogen_mode: str = "atoms",
        hydrogens_in_xray: bool = True,
        twin_law: Optional[str] = None,
        twin_fraction: float = 0.0,
        refine_twin_fraction: bool = False,
        twin_close_free_set: bool = True,
    ):
        """Initialize Refinement, fully if ``data_file`` and ``pdb`` are both given.

        Without them this is an empty shell: empty submodules and no data, scaler
        parameters or targets, so it cannot take a checkpoint.

        Parameters
        ----------
        data_file : str or os.PathLike, optional
            Path to the MTZ or CIF file holding reflection data.
        pdb : str or os.PathLike, optional
            Path to the PDB or CIF file holding the initial model.
        cif : str or list of str, optional
            Restraint dictionary file(s) for residues the monomer library lacks. Given to
            the model at construction so hydrogen generation on load reads it too.
        max_res : float, optional
            High-resolution cutoff; defaults to the data's own limit.
        device : torch.device, optional
            Computation device. Defaults to the configured default device.
        nbins : int, optional
            Number of resolution bins used to seed the scaler's scale. Default 10.
        n_iso_coeff : int, optional
            Number of Chebyshev terms in the scaler's isotropic scale. Default 6.
        column_names : dict, optional
            Mapping of logical column roles to MTZ column labels. MTZ input only: an
            SF-mmCIF ``data_file`` has no columns to choose, so it raises there.
        wavelength : float, optional
            X-ray wavelength of the data in Angstroms. Given, the model includes the
            anomalous f'/f'' and the data may be read as Bijvoet pairs (see
            ``anomalous``). Default None, as is ``0``: no anomalous scattering and a
            Friedel-merged read.
        anomalous_threshold : float, optional
            Threshold controlling anomalous data handling. Default 0.5.
        french_wilson : bool, optional
            Derive amplitudes from intensities via French-Wilson. Set False to use
            existing ``F``/``SIGF`` columns when the MTZ also carries intensities.
        anomalous : bool, optional
            Anomalous (Bijvoet) load preference. None (default) loads Friedel pairs,
            enabling the model's f'' term, when a ``wavelength`` is given, the file has
            ``F(+)/F(-)`` (or ``I(+)/I(-)``) and no merged F or I is pinned in
            ``column_names``; True forces it; False forces a merged load.
        adp_mode : str, optional
            ADP parametrization: ``"isotropic"`` (default) refines a per-atom
            B-factor, ``"anisotropic"`` a 6-component U tensor for the atoms
            selected by ``aniso_selection`` (see
            :meth:`Model.set_adp_mode <torchref.model.model.Model.set_adp_mode>`).
            ``"field"`` / ``"field_aniso"`` replace it with a node field, sized for this
            data set by :meth:`set_adp_representation`; ``"preserve"`` leaves the
            file's own ADPs untouched.
        adp_mode_set : str, optional
            Displacement-mode set for ``adp_mode="field_aniso"`` --- ``"rigid"`` is TLS,
            ``"rigid_dilation"`` adds uniform breathing. See
            :data:`~torchref.model.disorder_field.MODE_SETS`.
        n_nodes : int, optional
            Explicit node count for a field mode. Default None sizes it from the data
            through ``reflections_per_adp_parameter``.
        reflections_per_adp_parameter : float, optional
            Work reflections per ADP parameter a field is sized to hold. Default 7,
            which is where a node field peaks and what PDB-REDO holds.
        xray_mode : str, optional
            X-ray target taxonomy row; see :meth:`set_xray_target_mode`.
        sigma_a_max, shrink : optional
            ``sigma_A`` estimator knobs; see
            :mod:`torchref.refinement.model_error_estimation.sigma_a`.
        scale_target : str, optional
            Objective the scale fit minimises; see
            :meth:`torchref.scaling.scaler_base.ScalerBase.refine_lbfgs`.
        aniso_selection : str, optional
            Phenix-style selection of atoms refined anisotropically when
            ``adp_mode="anisotropic"``. Defaults to all non-water heavy atoms.
        hydrogens : {"keep", "add", "strip"}, optional
            What loading the model does with its hydrogens: keep the file's (default),
            also generate the missing ones, or remove them all.
        hydrogen_mode : {"atoms", "riding"}, optional
            Hydrogens as refinable atoms (default) or riding on their parents.
        hydrogens_in_xray : bool, optional
            Whether hydrogens contribute to the structure factors. Default True. They
            take part in the restraints either way.
        twin_law : str, optional
            Reciprocal-space law of a two-domain twin, e.g. ``'-h,-k,l'``. Given, the data
            are refined as twinned from the first scale fit on; see :meth:`set_twin`.
            ``xray_mode`` must support twinning (``ml_i_twin``, ``nll_i``, ``nll``,
            ``ls``).
        twin_fraction : float, optional
            Starting or fixed twin fraction in ``[0, 0.5]``. Default 0.
        refine_twin_fraction : bool, optional
            Estimate the fraction after the first scale fit and at every scale refresh.
            Default False.
        twin_close_free_set : bool, optional
            Keep twin mates in one set by moving work reflections whose mate is free
            into the free set. Default True.

        Raises
        ------
        ValueError
            If only one of ``data_file`` and ``pdb`` is given, ``anomalous=True``
            without a ``wavelength``, or ``column_names`` with a CIF ``data_file``.
        """
        if (data_file is None) != (pdb is None):
            raise ValueError(
                "data_file and pdb must be given together, or both left out for an "
                f"empty shell; got data_file={data_file!r}, pdb={pdb!r}"
            )
        if data_file is not None:
            data_file, pdb = os.fspath(data_file), os.fspath(pdb)
        super().__init__()
        # Refinement constructs its own submodules from file paths, so
        # there is nothing to reconcile yet — ``resolve_device`` with no
        # modules just normalises ``device`` (or returns the default).
        self.device = resolve_device(device=device)
        self.data_file = data_file
        self.pdb = pdb
        self.history = dict()
        self.max_res = max_res
        self.nbins = nbins
        self.n_iso_coeff = n_iso_coeff
        self.wavelength = wavelength
        self.anomalous_threshold = anomalous_threshold
        self.french_wilson = french_wilson
        self.anomalous = anomalous
        # ADP parametrization: 'isotropic' (default) refines per-atom B;
        # 'anisotropic' refines a 6-component U for atoms matched by
        # aniso_selection (default all non-water heavy atoms). Applied to the
        # model right after load, before scaling/restraints/targets.
        self.adp_mode = adp_mode
        self.aniso_selection = aniso_selection
        # Node-field settings. adp_mode_set names the displacement-mode set; n_nodes
        # None means "size it from the data", which is what set_adp_representation does.
        self.adp_mode_set = adp_mode_set
        self.n_nodes = n_nodes
        self.reflections_per_adp_parameter = reflections_per_adp_parameter
        # Everything the x-ray targets are built from must be set BEFORE
        # _init_targets() further down this __init__ (it also calls get_scales()).
        # They are read back through _xray_target_kwargs(), which is the single
        # source of truth for target construction -- see the note there.
        self.scale_target = scale_target
        self.xray_mode = xray_mode
        self.sigma_a_max = sigma_a_max
        self.shrink = shrink
        # Without a wavelength there is no f'' to tell Friedel mates apart, so a
        # Bijvoet read would only split each acentric reflection into two
        # observations of one modelled amplitude.
        if self.wavelength is None or float(self.wavelength) == 0.0:
            if self.anomalous:
                raise ValueError(
                    "anomalous=True reads F(+)/F(-) as Bijvoet pairs for the f'' "
                    "term, which needs the wavelength the data were collected at; "
                    "pass wavelength=..."
                )
            self.wavelength = None
            self.anomalous = False

        # Persistent state and logger (created lazily)
        self._loss_state: Optional[LossState] = None
        self._loss_leaves_key = IdentityKey()
        self._logger: Optional[Logger] = None

        # Static weighting scheme holding the default group base weights. This
        # is the transparent, first-class home for the data/prior balance;
        # _create_loss_state applies it to the LossState. Reassign self.weighting
        # to a different BaseWeighting to change the scheme.
        self.weighting = ManualWeighting(DEFAULT_GROUP_WEIGHTS)

        if data_file is None and pdb is None:
            self.reflection_data = ReflectionData(device=self.device)
            self.model = ModelFT(
                device=self.device,
                wavelength=self.wavelength,
                anomalous_threshold=self.anomalous_threshold,
                hydrogens=hydrogens,
                hydrogen_mode=hydrogen_mode,
                cif_path=cif,
                hydrogens_in_xray=hydrogens_in_xray,
            )
            self.scaler = Scaler(
                device=self.device, nbins=self.nbins,
                n_iso_coeff=self.n_iso_coeff,
            )
            return

        # Full initialization with file paths
        try:
            self.to(self.device)
            self.reflection_data = ReflectionData(device=self.device)
            if data_file.endswith(".mtz"):
                self.reflection_data.load_mtz(
                    data_file,
                    column_names=column_names,
                    french_wilson=self.french_wilson,
                    anomalous=self.anomalous,
                )
            elif data_file.endswith(".cif"):
                if column_names:
                    raise ValueError(
                        f"column_names selects MTZ columns; {data_file} is "
                        "SF-mmCIF, which has no column choice to override."
                    )
                self.reflection_data.load_cif(data_file, anomalous=self.anomalous)
            else:
                raise ValueError(
                    f"Unsupported data file format: {data_file}. Supported formats are .mtz and .cif"
                )
            if max_res is not None:
                try:
                    max_res_val = float(max_res)
                except (TypeError, ValueError):
                    raise ValueError(f"max_res must be a float > 0, got {max_res!r}")
                if max_res_val <= 0:
                    raise ValueError(f"max_res must be > 0, got {max_res_val}")
                self.reflection_data = self.reflection_data.filter_by_resolution(
                    d_min=max_res_val
                )
                self.max_res = max_res_val
            else:
                self.max_res = self.reflection_data.d_min
            self.model = ModelFT(
                max_res=self.max_res,
                device=self.device,
                wavelength=self.wavelength,
                anomalous_threshold=self.anomalous_threshold,
                hydrogens=hydrogens,
                hydrogen_mode=hydrogen_mode,
                hydrogens_in_xray=hydrogens_in_xray,
                # Before load, not after: generation on load reads this dictionary.
                cif_path=cif,
                # Apply the f'' (Bijvoet) term only when the data were loaded as
                # explicit Friedel pairs; merged data gate it off.
                apply_bijvoet=not self.reflection_data.friedel_merged,
            )
            if pdb.endswith(".cif"):
                self.model.load_cif(pdb)
            elif pdb.endswith(".pdb"):
                self.model.load_pdb(pdb)
            else:
                raise ValueError(
                    f"Unsupported model file format: {pdb}. Supported formats are .pdb and .cif"
                )

            self._sync_model_cell_to_data()
            # Set the ADP parametrization before scaling/restraints/targets so all
            # structure-factor evaluation sees the chosen representation. Routed through
            # set_adp_representation rather than straight to the model: a field mode has
            # to be sized from the reflection count, which the model does not know.
            # Targets do not exist yet, so it will not try to rebuild them.
            self.set_adp_representation(
                self.adp_mode,
                mode_set=self.adp_mode_set,
                n_nodes=self.n_nodes,
                reflections_per_parameter=self.reflections_per_adp_parameter,
            )
            self.setup_scaler()
            if twin_law is not None:
                # Before the targets: the twin mask and the closed free set change the
                # subsets they are built on, and the first scale fit must be twinned.
                self._install_twin(twin_law, twin_fraction, twin_close_free_set)
            # The CIF path went in at construction; build the restraints over it now.
            self.model.restraints
            self._freeze_unrestrained_residues()

            # Initialize target functions (instantiated once, evaluated each iteration)
            self._init_targets()
            if twin_law is not None and refine_twin_fraction:
                self._twin["refine"] = True
                self.refine_twin_fraction()
                self.refine_scaler()

        except Exception as e:
            if get_debug_checks():
                self.debug_on_error(e)
            raise e

    def _freeze_unrestrained_residues(self):
        """Freeze xyz of multi-atom, non-water residues holding an unrestrained atom.

        An atom in no bond/angle/torsion/plane/chiral restraint has nothing holding
        its position (usually a ligand whose monomer CIF was not found), so refining
        it against X-ray alone distorts the geometry. Waters and single-atom residues
        are exempt; B-factors and occupancy stay refinable. Must run after restraints
        are built.
        """
        model = self.model
        ctx = getattr(model, "ctx", None)
        topology = getattr(ctx, "topology", None)
        restraints = getattr(ctx, "restraints", None)
        acc = None if restraints is None else restraints.restraints
        if topology is None or acc is None:
            return
        n = topology.n_atoms

        # 1. atoms that appear in at least one geometry restraint
        restrained = set()

        def mark(idx):
            if idx is None or len(idx) == 0:
                return
            for v in torch.as_tensor(idx).reshape(-1).tolist():
                if 0 <= v < n:
                    restrained.add(int(v))

        for rtype in ("bond", "angle", "torsion", "plane"):
            try:
                if rtype in acc:
                    for _origin, data in acc[rtype].items():
                        if isinstance(data, dict):
                            mark(data.get("indices"))
            except Exception:
                pass
        try:
            if "chiral" in acc:
                mark(acc["chiral"]["indices"])
        except Exception:
            pass

        # 2. group atoms into residues (positional, aligned with xyz)
        columns = topology.columns()
        resname = columns["resname"].tolist()
        icode = columns["icode"].tolist()
        chainid = columns["chain"].tolist()
        resseq = [str(r) for r in columns["resseq"].tolist()]
        res_atoms = {}
        for i in range(n):
            res_atoms.setdefault(
                (chainid[i], resseq[i], icode[i], resname[i]), []
            ).append(i)

        # 3. residues with an unrestrained atom (skip water + single-atom residues)
        from torchref.topology.residue_graph import WATER_RESNAMES as WATER

        freeze_idx, frozen_res = [], []
        for (c, rs, ic, rn), atoms in res_atoms.items():
            if rn in WATER or len(atoms) <= 1:
                continue
            if any(i not in restrained for i in atoms):
                freeze_idx.extend(atoms)
                frozen_res.append(f"{c}/{rn}{rs}")
        if not freeze_idx:
            return

        # 4. freeze xyz of those atoms (same path as freeze_selection)
        model.xyz_mask[torch.tensor(freeze_idx, dtype=get_int_dtype())] = False
        model.apply_mask_to_parameter("xyz")
        shown = frozen_res[:20] + (["..."] if len(frozen_res) > 20 else [])
        log.warning(
            f"Froze xyz for {len(freeze_idx)} atom(s) in {len(frozen_res)} "
            f"residue(s) with incomplete restraints: {shown}"
        )

    def _xray_target_kwargs(self) -> dict:
        """Every configuration value the x-ray targets are built from, in one place.

        **Keep this the only place the kwargs are spelled out.** Both construction
        paths go through it; a second build site silently reverts whatever it forgets
        to pass. The ``getattr`` fallbacks are required: the ensemble path builds
        targets before these attributes exist.
        """
        return dict(
            model=self.model,
            data=self.reflection_data,
            scaler=self.scaler,
            sigma_a_max=getattr(self, "sigma_a_max", SIGMA_A_MAX),
            shrink=getattr(self, "shrink", SHRINK_ENABLED),
        )

    def _build_xray_targets(self, mode: str) -> None:
        """Build the work/test x-ray targets for ``mode`` with the full configuration."""
        if getattr(self, "_twin", None) is not None:
            self._require_twinnable(mode)
        kw = self._xray_target_kwargs()
        self.xray_target_work = create_xray_target(
            mode=mode, use_work_set=True, **kw
        )
        self.xray_target_test = create_xray_target(
            mode=mode, use_work_set=False, **kw
        )
        self.xray_mode = mode

    # ------------------------------------------------------------------
    # Twinning.
    # ------------------------------------------------------------------

    @staticmethod
    def _require_twinnable(mode: str) -> None:
        """Raise ``ValueError`` unless x-ray mode ``mode`` supports twinning."""
        from .targets.xray._specs import XRAY_TARGETS

        if not XRAY_TARGETS.by_name(mode).target_cls.supports_twinning:
            raise ValueError(
                f"x-ray mode {mode!r} cannot be twinned: its likelihood describes one "
                "untwinned structure factor. Use 'ml_i_twin' (intensities) or "
                "'nll_i', 'nll', 'ls'."
            )

    def set_twin(
        self,
        twin_law: str,
        twin_fraction: float = 0.0,
        refine_fraction: bool = False,
        close_free_set: bool = True,
    ) -> "Refinement":
        """Refine against data from a two-domain twin.

        Converts the scaler in place into a :class:`~torchref.scaling.twin.TwinScaler`,
        so the losses, the R-factors and the scale fit all see
        ``(1 - a) I(h) + a I(T h)``, and rebuilds the x-ray targets, whose mode must
        support twinning (``ml_i_twin``, ``nll_i``, ``nll``, ``ls``). Reflections whose
        mate is not in the data are masked (``masks["twin_mate"]``). The constructor's
        ``twin_law`` does the same before the first scale fit.

        Parameters
        ----------
        twin_law : str
            Twin law in reciprocal space, e.g. ``'-h,-k,l'``; see
            :func:`~torchref.base.reciprocal.twinning.parse_twin_law`.
        twin_fraction : float, optional
            Starting or fixed ``a`` in ``[0, 0.5]``. Default 0.
        refine_fraction : bool, optional
            Estimate ``a`` now and at every scale refresh with
            :meth:`refine_twin_fraction`. Default False.
        close_free_set : bool, optional
            Move every work reflection whose mate is free into the free set, so no free
            reflection is predicted from a working one. Default True: deposited free
            sets ignore twinning, and R-free is then optimistic.

        Returns
        -------
        Refinement
            ``self``.

        Raises
        ------
        ValueError
            If the x-ray mode cannot be twinned, the law is malformed or a symmetry of
            the data (it then relates no two reflections), or the fraction is out of
            range. The refinement and its data are then unchanged.

        Warnings
        --------
        The twin index is built on the data as loaded. Call this after any resolution
        cut or reindexing of ``reflection_data``.
        """
        self._install_twin(twin_law, twin_fraction, close_free_set)
        self._build_xray_targets(self.xray_mode)
        self.reset_loss_state()
        if refine_fraction:
            self._twin["refine"] = True
            self.refine_twin_fraction()
            self.refine_scaler()
        return self

    def _install_twin(self, twin_law, twin_fraction, close_free) -> None:
        """Twin the scaler, mask unmatched reflections and close the free set.

        Everything that can be refused is checked before the first change.
        """
        from torchref.scaling.twin import (
            TwinScaler,
            prepare_twinned_data,
            validated_twin_index,
        )

        self._require_twinnable(self.xray_mode)
        index = validated_twin_index(self.reflection_data, twin_law, twin_fraction)
        if not isinstance(self.scaler, TwinScaler):
            TwinScaler.convert(self.scaler)
        self.scaler.set_twin(twin_law, twin_fraction, index=index)
        n_moved = prepare_twinned_data(self.reflection_data, index, close_free)
        self._twin = {"law": twin_law, "fraction": float(twin_fraction), "refine": False}
        log.info(
            f"Twin law {twin_law}: mate measured for {int(index.found.sum())}/"
            f"{len(index.found)} reflections; twin fraction {twin_fraction:.4f}; "
            f"{n_moved} work reflections moved to the free set"
        )

    @property
    def twin_fraction(self) -> Optional[float]:
        """The twin fraction in use, or None when the data are not treated as twinned."""
        twin = getattr(self, "_twin", None)
        return None if twin is None else twin["fraction"]

    def refine_twin_fraction(self):
        """Re-estimate the twin fraction from the work-set intensities and apply it.

        Uses :func:`~torchref.refinement.model_error_estimation.twin_fraction.estimate_twin_fraction`
        on the scaler's **untwinned** prediction at the current coordinates and scale --
        a profile over ``a`` with a free slope and intercept per resolution shell, not a
        gradient step of the x-ray target, which is biased toward 0.5 by model error
        (see that module). Amplitude-only data are squared.

        Returns
        -------
        TwinFractionEstimate
            The estimate, also logged, and applied to the scaler unless it sets
            ``alternative_setting``: such data need reindexing, no fraction describes
            them, and the one in use is kept.
        """
        from torchref.refinement.model_error_estimation.twin_fraction import (
            estimate_twin_fraction,
        )

        twin = getattr(self, "_twin", None)
        if twin is None:
            raise RuntimeError("set_twin() first: no twin law is set")
        sub = self.reflection_data.work
        with torch.no_grad():
            I_calc = self.scaler.untwinned(self.get_fcalc(recalc=True)).abs() ** 2
            obs_sub = sub.I if sub.I is not None else sub.F**2
            I_obs = torch.full_like(I_calc, float("nan"))
            I_obs[sub.indices] = obs_sub.to(I_calc.dtype)
            mask = torch.isfinite(I_obs) & self.scaler.twin_found
            _, dss = self.xray_target_work._geom()
            est = estimate_twin_fraction(I_obs, I_calc, self.scaler.twin_index, mask, dss)
        if est.alternative_setting:
            log.warning(f"Twin fraction kept at {twin['fraction']:.4f}")
            return est
        self.scaler.set_twin_fraction(est.twin_fraction)
        twin["fraction"] = est.twin_fraction
        log.info(
            f"Twin fraction estimate: {est.twin_fraction:.4f} +- {est.stderr:.4f} "
            f"({est.n_reflections} work reflections)"
        )
        return est

    # ------------------------------------------------------------------
    # ADP representation.
    # ------------------------------------------------------------------

    FIELD_MODES = ("field", "field_aniso")

    def _field_parameters_per_node(self, mode, mode_set, refine_node_positions):
        """Storage columns one node costs: payload + log sigma + optional offset.

        Read off the payload rather than tabulated, so a new payload cannot silently
        desynchronise the budget arithmetic from what the field actually allocates.
        """
        from torchref.model.disorder_field import (
            AnisotropicPayload,
            IsotropicPayload,
            ModeCovariancePayload,
        )

        if mode_set is not None:
            payload = ModeCovariancePayload(mode_set)
        elif mode == "field_aniso":
            payload = AnisotropicPayload()
        else:
            payload = IsotropicPayload()
        return payload.width + 1 + (3 if refine_node_positions else 0)

    def nodes_for_reflection_budget(
        self,
        mode: str = "field_aniso",
        mode_set: str = None,
        reflections_per_parameter: float = DEFAULT_REFLECTIONS_PER_ADP_PARAMETER,
        refine_node_positions: bool = True,
    ) -> int:
        """Node count giving ``reflections_per_parameter`` work reflections per ADP parameter.

        Node count follows the work-set reflection count (what the refinement fits, and
        what PDB-REDO's ``NREFCNT`` counts), which is why this lives on the refinement
        rather than on :class:`~torchref.model.model.Model`.

        Parameters
        ----------
        mode : {"field", "field_aniso"}, optional
            Field mode whose per-node payload is counted.
        mode_set : str, optional
            Displacement-mode set for ``mode="field_aniso"``; see
            :data:`~torchref.model.disorder_field.MODE_SETS`.
        reflections_per_parameter : float, optional
            Work reflections each ADP parameter should hold.
        refine_node_positions : bool, optional
            Count the three position-offset parameters of each node.

        Returns
        -------
        int
            At least 2 --- a single node has no spatial structure to express.
        """
        per_node = self._field_parameters_per_node(
            mode, mode_set, refine_node_positions
        )
        n_work = int(self.data.work.n)
        budget = n_work / float(reflections_per_parameter)
        return max(2, int(round(budget / per_node)))

    def set_adp_representation(
        self,
        mode: str,
        mode_set: str = None,
        n_nodes: int = None,
        reflections_per_parameter: float = DEFAULT_REFLECTIONS_PER_ADP_PARAMETER,
        k_neighbors: int = 12,
        refine_node_positions: bool = True,
        aniso_selection: str = None,
    ):
        """Switch the ADP parametrization, sizing it for this data set.

        The refinement sizes a field because node count follows the work-set reflection
        count, which :meth:`Model.set_adp_mode <torchref.model.model.Model.set_adp_mode>`
        cannot see. The loss is **not** rebalanced: smoothness comes from the
        parametrisation, so a field needs less regularisation than a per-atom model,
        not reweighted priors.

        Safe to call after construction: the targets and scales are rebuilt afterwards,
        which is what the model's own "run once at setup" caveat is about.

        Parameters
        ----------
        mode : str
            Any mode :meth:`~torchref.model.model.Model.set_adp_mode` accepts.
            ``"field"`` and ``"field_aniso"`` are sized for this data set; the per-atom
            modes pass straight through.
        mode_set : str, optional
            Displacement-mode set for ``mode="field_aniso"``; see
            :data:`~torchref.model.disorder_field.MODE_SETS`.
        n_nodes : int, optional
            Explicit node count, bypassing the reflection budget entirely.
        reflections_per_parameter : float, optional
            Target work reflections per ADP parameter when ``n_nodes`` is not given.
        k_neighbors : int, optional
            Candidate nodes per atom for a field mode, capped at the node count.
        refine_node_positions : bool, optional
            Give each node a refinable position offset, three parameters per node that
            the budget counts.
        aniso_selection : str, optional
            Phenix-style selection of the atoms made anisotropic. None falls back to the
            refinement's ``aniso_selection``.

        Returns
        -------
        dict
            What was applied: mode, mode set, node count, parameter count and the
            reflections-per-parameter actually achieved. Worth logging --- the achieved
            ratio differs from the requested one by the integer rounding of node count.
        """
        is_field = mode in self.FIELD_MODES
        if mode_set is not None and mode != "field_aniso":
            raise ValueError(
                f"mode_set={mode_set!r} describes an anisotropic displacement field; "
                'use mode="field_aniso".'
            )

        if is_field and n_nodes is None:
            n_nodes = self.nodes_for_reflection_budget(
                mode, mode_set, reflections_per_parameter, refine_node_positions
            )

        self.model.set_adp_mode(
            mode,
            aniso_selection if aniso_selection is not None else self.aniso_selection,
            n_nodes=n_nodes,
            k_neighbors=min(k_neighbors, n_nodes) if is_field else k_neighbors,
            refine_node_positions=refine_node_positions,
            mode_set=mode_set,
        )
        self.adp_mode = mode
        self.adp_mode_set = mode_set

        # Targets hold per-atom index tensors keyed off the old parametrization, the
        # scales were fitted against the old F_calc, and which ADP restraints even apply
        # is a property of the representation -- so the component set changes, not just
        # the weights. reset_loss_state is what makes the next access register the new
        # set; it also drops the Logger, which holds a reference to the old state and
        # would otherwise keep recording into it.
        if getattr(self, "adp_target", None) is not None:
            self._init_targets()
            self.reset_loss_state()

        n_par = sum(p.numel() for p in self.model.parameters_of_types(("adp", "u")))
        applied = dict(
            mode=mode, mode_set=mode_set, n_nodes=n_nodes, n_adp_parameters=int(n_par),
            reflections_per_parameter=(
                float(self.data.work.n) / n_par if n_par else float("inf")
            ),
        )
        if enabled(log, logging.INFO):
            label = mode if mode_set is None else f"{mode}/{mode_set}"
            log.info(
                f"ADP representation: {label}"
                + (f", {n_nodes} nodes" if is_field else "")
                + f", {n_par} parameters, "
                f"{applied['reflections_per_parameter']:.1f} work reflections each"
            )
        return applied

    def _init_targets(self, xray_mode: str = None):
        """Build the x-ray, geometry and ADP targets and initialise the scales.

        ``xray_mode`` defaults to ``self.xray_mode``.
        """
        if xray_mode is None:
            xray_mode = getattr(self, "xray_mode", "ml")
        self._build_xray_targets(xray_mode)

        self.geometry_target = TotalGeometryTarget(self.model)

        self.adp_target = TotalADPTarget(self.model)

        # Initialize scaler scales (overall scale, anisotropic U, bulk solvent)
        # so the scaler-regularization targets have valid parameters to read.
        self.get_scales()

        log.info(f"Initialized targets with xray_mode='{xray_mode}'")

    def set_xray_target_mode(self, mode: str):
        """
        Change the X-ray target mode.

        Parameters
        ----------
        mode : str
            X-ray target mode: 'ml' (default), 'ml_noalpha', 'ml_full', 'ml_i',
            'nll_beta', 'nll', 'nll_i', 'ls', 'ls_wunit_k1'. See
            :mod:`torchref.refinement.targets.xray._specs` for the taxonomy.
        """
        self._build_xray_targets(mode)
        # Reset loss state since targets changed
        self.reset_loss_state()
        log.info(f"Changed X-ray target mode to '{mode}'")

    @property
    def data(self):
        """``reflection_data`` under the name the weighting modules expect."""
        return self.reflection_data

    @property
    def loss_state(self) -> LossState:
        """The persistent :class:`~torchref.refinement.loss_state.LossState`, created on
        first access and reused across refinement cycles (targets registered once,
        weights re-applied).

        Targets hold the model and keep their own per-atom state current, so the
        state survives a change of the model's atom set (:meth:`Model.add_atoms
        <torchref.model.model.Model.add_atoms>`, ``remove_atoms``, ``solvate``) with
        its weights and logger. Only the parameter leaves it probed belong to the
        atoms that were there before, and are probed again: one forward per target.
        """
        if self._loss_state is None:
            self._loss_state = self._create_loss_state()
            self._loss_leaves_key = IdentityKey(atom_set(self.model))
        elif not self._loss_leaves_key.matches(atom_set(self.model)):
            self._loss_leaves_key = IdentityKey(atom_set(self.model))
            self._loss_state.refresh_loss_leaves()
        return self._loss_state

    @property
    def logger(self) -> Logger:
        """The :class:`~torchref.refinement.logger.Logger` bound to :attr:`loss_state`,
        created on first access."""
        if self._logger is None:
            self._logger = Logger(state=self.loss_state, verbose=_stats_tier())
        else:
            self._logger.verbose = _stats_tier()
        return self._logger

    def reset_loss_state(self) -> None:
        """Drop the persistent LossState and Logger so targets are re-registered.

        Required after changing target modes or reinitializing targets; without it
        the stale state keeps serving the old targets and weights.
        """
        self._loss_state = None
        self._logger = None

    def set_hydrogen_mode(self, mode: str) -> "Refinement":
        """Switch the model's hydrogen parametrisation and reset the engine state.

        Parameters
        ----------
        mode : {"atoms", "riding"}
            See :meth:`Model.set_hydrogen_mode
            <torchref.model.model.Model.set_hydrogen_mode>`.

        Returns
        -------
        Refinement
            Self, for chaining.

        Notes
        -----
        The coordinate wrapper is replaced, so the persistent ``LossState`` is dropped
        and rebuilt on the next step. Call between macro cycles, never inside one.
        """
        self.model.set_hydrogen_mode(mode)
        self.reset_loss_state()
        return self

    def refine_scaler(self):
        """Refit the scaler against the current model.

        **The only place a scale gets fitted.** Every driver routes here, so the scale the
        in-run R-factor is computed from is the one an external 0-cycle score would produce.

        Warm: the existing scale is the starting point and carries across macrocycles. For a
        cold start -- fresh ``c_iso``, rebuilt solvent and anisotropy -- call
        :meth:`get_scales`.

        The objective is ``self.scale_target``, not the body target: scaling is a
        nuisance-magnitude fit that need not carry a model-error term, ``alpha`` is degenerate
        with the scale being fitted, and for ``ml_full`` the body target would put a 32-node
        quadrature inside every line-search evaluation. The fit runs on the same
        :class:`~torchref.refinement.loss_state.LossState` machinery as the body steps,
        differing only in the loss and in exposing only the scaler's parameters to the
        optimizer; see :meth:`~torchref.scaling.scaler_base.ScalerBase.refine_lbfgs`.

        Returns
        -------
        dict or None
            The scaler's per-step metrics, or None when there is no scaler.
        """
        if not hasattr(self, "scaler") or self.scaler is None:
            return None
        return self.scaler.refine_lbfgs(
            scale_target=getattr(self, "scale_target", DEFAULT_SCALE_TARGET)
        )

    def get_scales(self):
        """Cold-start the scaler against the current model: ``initialize()`` then
        :meth:`refine_scaler`.

        ``initialize()`` *replaces* ``c_iso`` with a fresh parameter and rebuilds the
        solvent and anisotropy terms, so this discards a refined scale. Use it at
        construction, when the model has been swapped, or for a one-shot 0-cycle score;
        inside a macrocycle loop call :meth:`refine_scaler` instead.
        """
        if not hasattr(self, "scaler") or self.scaler is None:
            return None
        self.scaler.initialize()
        return self.refine_scaler()

    def setup_scaler(self):
        """Construct ``self.scaler`` from ``self._scaler_class`` (default
        :class:`~torchref.scaling.scaler.Scaler`), wired to the current model, data,
        ``nbins``, ``n_iso_coeff`` and device."""
        cls = getattr(self, "_scaler_class", None) or Scaler
        self.scaler = cls(
            self.model,
            self.reflection_data,
            nbins=self.nbins,
            n_iso_coeff=self.n_iso_coeff,
            device=self.device,
        )
        twin = getattr(self, "_twin", None)
        if twin is not None:
            from torchref.scaling.twin import TwinScaler

            TwinScaler.convert(self.scaler).set_twin(twin["law"], twin["fraction"])

    def _sync_model_cell_to_data(
        self,
        axis_rtol: float = 0.01,
        angle_atol_deg: float = 1.0,
    ) -> None:
        """Always cast the reflection-data cell onto the model, warning if it differs.

        Mirrors cctbx's ``xrs.customized_copy(crystal_symmetry=data_sym)``: the data
        cell is authoritative because HKL indices are defined relative to it. **Atoms
        keep their Cartesian coordinates**, so fractional coordinates implicitly
        shift. Skipping the sync computes ``F_calc`` on the wrong basis and biases the
        gradient. The warning fires only past tolerance: any axis off by
        ``axis_rtol`` relative, or any angle by ``angle_atol_deg`` absolute.
        """
        if self.model is None or self.model.cell is None:
            return
        if self.reflection_data is None or self.reflection_data.cell is None:
            return
        m_t = self.model.cell.data
        d_t = self.reflection_data.cell.data
        m = m_t.detach().cpu().tolist()
        d = d_t.detach().cpu().tolist()
        axes_m, angles_m = m[:3], m[3:]
        axes_d, angles_d = d[:3], d[3:]
        axis_off = any(
            abs(am - ad) / max(abs(ad), 1e-12) >= axis_rtol
            for am, ad in zip(axes_m, axes_d)
        )
        angle_off = any(
            abs(gm - gd) >= angle_atol_deg
            for gm, gd in zip(angles_m, angles_d)
        )
        if axis_off or angle_off:
            log.warning(
                "PDB CRYST1 cell disagrees with reflection-data cell beyond "
                f"tolerance (axes ≥ {axis_rtol * 100:g}% or angles ≥ "
                f"{angle_atol_deg:g}°). Casting the data cell onto the model "
                "(HKL indices are defined relative to it). Atoms keep "
                "Cartesian coordinates; fractional coordinates implicitly "
                "shift. Mirrors cctbx's "
                "`xrs.customized_copy(crystal_symmetry=data_sym)`.\n"
                f"  PDB  cell: {m}\n"
                f"  data cell: {d}"
            )
        self.model.cell = self.reflection_data.cell.clone()
        self.model.reset_cache()

    def parameters(self, recurse: bool = True):
        """Unique parameters of this module and, with ``recurse``, its submodules.

        Deduplicates ``Module.parameters()`` in order, so a tensor shared between two
        submodules is not handed to the optimizer twice. Returns a list, not a
        generator.
        """
        params = list[Any](super().parameters(recurse))
        seen = set()
        unique_params = []
        for p in params:
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                unique_params.append(p)
        return unique_params

    def get_fcalc(self, hkl=None, recalc=False):
        """Complex ``F_calc`` per reflection, from the model.

        Parameters
        ----------
        hkl : array_like, optional
            Reflection indices. None evaluates on the data's own reflections via
            ``reflection_data.structure_factors``, returning the canonical-ASU
            convention. An explicit ``hkl`` is used as given.
        recalc : bool, optional
            Force recomputation rather than reusing the cached SF.
        """
        if hkl is None:
            return self.reflection_data.structure_factors(self.model, recalc=recalc)
        return self.model(hkl, recalc=recalc)

    def get_fcalc_scaled(self, hkl=None, recalc=False):
        """``scaler(F_calc)``; see :meth:`get_fcalc` for ``hkl`` and ``recalc``."""
        fcalc = self.get_fcalc(hkl, recalc=recalc)
        fcalc_scaled = self.scaler(fcalc)
        return fcalc_scaled

    def adp_loss(self):
        """Total ADP loss: bond-based B similarity, locality smoothness, and the
        shifted inverse-gamma distribution prior registered by ``TotalADPTarget``."""
        return self.adp_target()

    def get_F_calc(self, hkl=None, recalc=False):
        """``|F_calc|``; see :meth:`get_fcalc` for ``hkl`` and ``recalc``."""
        return torch.abs(self.get_fcalc(hkl, recalc=recalc))

    def get_F_calc_scaled(self, hkl=None, recalc=False):
        """``|scaler(F_calc)|``; see :meth:`get_fcalc` for ``hkl`` and ``recalc``."""
        return torch.abs(self.get_fcalc_scaled(hkl, recalc=recalc))

    def nll_xray(self):
        """``(work_nll, test_nll)`` from the two instantiated x-ray targets."""
        return self.xray_target_work(), self.xray_target_test()

    def xray_loss_work(self) -> torch.Tensor:
        """X-ray loss on the work set."""
        return self.xray_target_work()

    def bond_loss(self) -> torch.Tensor:
        """Bond-length NLL component of the geometry target."""
        return self.geometry_target["bond"]()

    def angle_loss(self) -> torch.Tensor:
        """Bond-angle NLL component of the geometry target."""
        return self.geometry_target["angle"]()

    def torsion_loss(self) -> torch.Tensor:
        """Torsion-angle NLL component of the geometry target."""
        return self.geometry_target["torsion"]()

    def geometry_loss(self) -> torch.Tensor:
        """Total geometry NLL (all components of ``TotalGeometryTarget``)."""
        return self.geometry_target()

    def _create_loss_state(self) -> LossState:
        """Register every target under its hierarchical name and apply
        :data:`DEFAULT_GROUP_WEIGHTS` via ``self.weighting``."""
        state = LossState(device=self.device)

        # Register X-ray target
        state.register_target("xray", self.xray_target_work)

        # Register geometry targets
        state.register_targets(self.geometry_target)

        # Register ADP targets
        state.register_targets(self.adp_target)
        # Scaler regularization targets require the scaler to actually have
        # the regularized parameters.
        if self.scaler is not None:
            n_ref = int(self.reflection_data.hkl.shape[0])
            if hasattr(self.scaler, "U"):
                state.register_target(
                    "adp/scaler_U",
                    ScalerURegularizationTarget(self.scaler, n_reflections=n_ref),
                )
            if (hasattr(self.scaler, "c_iso")
                    and self.scaler.c_iso.requires_grad):
                state.register_target(
                    "adp/scaler_log_scale",
                    ScalerLogScaleTrendTarget(self.scaler, n_reflections=n_ref),
                )

        # The weighting scheme returns a {component: weight} dict. This is the single
        # place the data/prior balance lives -- see DEFAULT_GROUP_WEIGHTS.
        state.set_weights(self.weighting(state))

        return state

    def create_loss_state(self) -> LossState:
        """A fresh configured LossState; prefer the persistent :attr:`loss_state`."""
        return self._create_loss_state()

    def complete_loss_state(self) -> "LossState":
        """Return the persistent :attr:`loss_state` without evaluating any target.

        Per-target values come from :meth:`LossState.aggregate
        <torchref.refinement.loss_state.LossState.aggregate>`. The cached
        active-parameter leaf set is *not* refreshed either. A stale leaf is
        only wasted backward work, never a wrong answer -- but after calling
        ``Model.freeze``/``unfreeze`` mid-run, call ``state.refresh_loss_leaves()``
        yourself.
        """
        return self.loss_state

    def collect_metrics(self) -> Dict[str, Any]:
        """R-factors, geometry and ADP stats for logging, unfiltered.

        Filtering by verbosity happens at display time, so the returned dict holds
        ``StatEntry`` objects rather than plain values.
        """
        metrics = {}

        with torch.no_grad():
            # R-factors (always essential)
            rwork, rfree = self.get_rfactor()
            metrics["rwork"] = (
                rwork
                if isinstance(rwork, float)
                else rwork.item() if hasattr(rwork, "item") else float(rwork)
            )
            metrics["rfree"] = (
                rfree
                if isinstance(rfree, float)
                else rfree.item() if hasattr(rfree, "item") else float(rfree)
            )
            metrics["rfree_gap"] = metrics["rfree"] - metrics["rwork"]
            if getattr(self, "_twin", None) is not None:
                metrics["twin_fraction"] = self._twin["fraction"]

            if hasattr(self, "geometry_target"):
                metrics["geometry"] = self.geometry_target.stats()
            if hasattr(self, "adp_target"):
                metrics["adp"] = self.adp_target.stats()

        return metrics

    def get_rfactor(self):
        """``(R_work, R_free)`` for the current model.

        Delegates to the work X-ray target, the single source of truth: R is
        computed from exactly the scaled ``|F_calc|`` the target's loss sees
        (the scaler's scaling, times for ``ls_wunit_k1`` the one closed-form K it
        refits). See :meth:`XrayTarget.get_rfactor
        <torchref.refinement.targets.xray.base.XrayTarget.get_rfactor>`.
        """
        return self.xray_target_work.get_rfactor()

    def write_out_mtz(self, out_mtz_path="refined_output.mtz", anomalous=None):
        """Write refined map coefficients to an MTZ file.

        Parameters
        ----------
        out_mtz_path : str
            Output MTZ path.
        anomalous : bool, optional
            True emits a phenix-style anomalous MTZ: maps and merged columns in the
            canonical ASU (Friedel mates merged by mean amplitude) plus unstacked
            ``F-obs(+/-)`` / ``F-model(+/-)`` on the same ASU index. False writes the
            per-row layout. None picks anomalous when the data were loaded as Bijvoet
            pairs (``reflection_data.friedel_merged`` is False).
        """
        with torch.no_grad():
            # Canonical-ASU convention, row-aligned with reflection_data.hkl --
            # the index write_mtz emits as H,K,L.
            fcalc = self.scaler(self.get_fcalc())
            self.reflection_data.write_mtz(out_mtz_path, fcalc, anomalous=anomalous)

    def collect_deposition_metadata(self, metadata=None):
        """Collect refinement statistics into a ``RefinementMetadata``.

        Parameters
        ----------
        metadata : RefinementMetadata, optional
            Existing metadata to merge with (e.g. input-file pass-through).
            Refinement statistics take precedence over pass-through values.
        """
        from torchref.io.metadata import RefinementMetadata

        refinement_meta = RefinementMetadata.from_refinement(self)

        # Merge with input file metadata if available
        if metadata is not None:
            return metadata.merge(refinement_meta)

        # Merge with pass-through headers from input file
        if self.model.ctx.input_file:
            input_file = self.model.ctx.input_file
            if input_file.endswith(".pdb"):
                input_meta = RefinementMetadata.from_pdb_file(input_file)
            elif input_file.endswith((".cif", ".mmcif")):
                input_meta = RefinementMetadata.from_cif_file(input_file)
            else:
                input_meta = None
            if input_meta is not None:
                return input_meta.merge(refinement_meta)

        return refinement_meta

    def write_out_pdb(self, out_pdb_path="refined_output.pdb", metadata=None):
        """Write refined PDB with optional metadata header.

        Parameters
        ----------
        out_pdb_path : str
            Output PDB file path.
        metadata : RefinementMetadata, optional
            Metadata for PDB header. If None, auto-collected from refinement.
        """
        if metadata is None:
            metadata = self.collect_deposition_metadata()
        self.model.write_pdb(out_pdb_path, metadata=metadata)

    def write_out_cif(self, out_cif_path="refined_output.cif", metadata=None):
        """Write refined coordinates as mmCIF with metadata.

        Parameters
        ----------
        out_cif_path : str
            Output mmCIF file path.
        metadata : RefinementMetadata, optional
            Metadata for mmCIF categories. If None, auto-collected from refinement.
        """
        if metadata is None:
            metadata = self.collect_deposition_metadata()
        self.model.write_cif(out_cif_path, metadata=metadata)

    def save_state(self, path: str):
        """``torch.save`` the full refinement state dict to ``path``."""
        torch.save(self.state_dict(), path)
        log.info(f"Saved refinement state to {path}")

    def load_state(self, path: str):
        """Load a :meth:`save_state` checkpoint into this instance.

        The checkpoint holds no reflection data, so the only restore path is to build
        the refinement from the same input files and settings as the saved one and then
        call this. Checkpoint entries that are not a parameter or buffer here (the
        model's cell, atom table and other metadata) are ignored. A data file without
        R-free flags gets a newly drawn free set on every build, so restoring from it
        changes the work/free split. A twinned refinement gets the saved twin fraction
        back; its law, like the other settings, must be set before the call.

        Parameters
        ----------
        path : str
            File written by :meth:`save_state`. Read with ``weights_only=False``, so
            only load files you trust.

        Raises
        ------
        RuntimeError
            If a parameter or buffer of this instance is missing from the checkpoint or
            has a different shape there, or if the checkpoint's twin law is not this
            instance's.
        """
        state_dict = torch.load(path, map_location=self.device, weights_only=False)
        # The mask and the free set follow from the law and are not in the checkpoint.
        twin = getattr(self, "_twin", None)
        law = None if twin is None else twin["law"]
        saved_law = state_dict.get("scaler.twin_law")
        if law != saved_law:
            raise RuntimeError(
                f"{path} was refined with twin law {saved_law!r}, this refinement has "
                f"{law!r}; build it with the same twin_law."
            )
        missing = self.load_state_dict(state_dict, strict=False).missing_keys
        if missing:
            raise RuntimeError(
                f"{path} lacks {len(missing)} parameter(s)/buffer(s) of this "
                f"refinement, e.g. {missing[:5]}; build the refinement from the same "
                "input files and settings as the saved one."
            )
        if twin is not None:
            twin["fraction"] = self.scaler.twin_fraction
        # The cached F_sol was computed from the solvent mask the checkpoint replaced.
        self.scaler._f_sol_raw = None
        log.info(f"Loaded refinement state from {path}")
