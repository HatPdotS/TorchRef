"""The information half of a :class:`~torchref.model.model.Model`.

:class:`ModelContext` holds what a model is loaded from and sits in -- cell, space
group, atom identity (:attr:`ModelContext.topology`, node-only), link records,
provenance, hydrogen policy and the geometry restraints -- as opposed to what is
refined, which lives only in the model's parameter wrappers. An atom table is read once,
by :meth:`ModelContext.from_atoms`, which splits it into the topology and the
:class:`AtomValues` the wrappers are built from; :meth:`ModelContext.from_sequence`
builds the same pair from chains of residue names, before any coordinates exist; every
other way of making a model goes through :meth:`ModelContext.derive`, and a model that
gains or loses atoms keeps its context and has
:meth:`ModelContext.replace_atoms` swap the topology under it. The topology object is
therefore the version of the atom set, and :func:`atom_set` hands it out as the key
for anything built over a model's atoms.

Mutable by design; prefer :meth:`ModelContext.copy` over editing in place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import torch

from torchref._logging import get_logger, quiet
from torchref.config import get_float_dtype, get_int_dtype, normalize_device
from torchref.utils.device_mixin import DeviceMixin

log = get_logger(__name__)

if TYPE_CHECKING:
    import pandas

    from torchref.symmetry import Cell, SpaceGroup
    from torchref.topology import Topology
    from torchref.topology.restraints import Restraints

#: Three-letter residue code to one-letter code, modified residues included.
THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "SEC": "U",
    "PYL": "O",
    # Common modified residues
    "MSE": "M",
    "CSE": "C",
    "SEP": "S",
    "TPO": "T",
    "PTR": "Y",
}

#: What to do with the hydrogens of the input atom table.
HYDROGEN_SOURCES = ("keep", "add", "strip")

#: How hydrogen rows are parametrised.
HYDROGEN_MODES = ("atoms", "riding")

#: Fields a derived context inherits from the one it was derived from.
_SETTINGS = (
    "cif_path",
    "hydrogens",
    "hydrogen_mode",
    "hydrogens_in_xray",
    "input_file",
    "peptide_links",
    "disulfides",
)


def check_hydrogen_policy(hydrogens: str, hydrogen_mode: str) -> None:
    """Raise ``ValueError`` unless ``(hydrogens, hydrogen_mode)`` is a valid pair.

    Parameters
    ----------
    hydrogens : {"keep", "add", "strip"}
    hydrogen_mode : {"atoms", "riding"}
    """
    if hydrogens not in HYDROGEN_SOURCES:
        raise ValueError(
            f"hydrogens must be one of {HYDROGEN_SOURCES}, got {hydrogens!r}"
        )
    if hydrogen_mode not in HYDROGEN_MODES:
        raise ValueError(
            f"hydrogen_mode must be one of {HYDROGEN_MODES}, got {hydrogen_mode!r}"
        )
    if hydrogens == "strip" and hydrogen_mode == "riding":
        raise ValueError(
            "hydrogen_mode='riding' requires hydrogens='keep' or 'add': you threw "
            "the hydrogens overboard and then asked them to ride."
        )


def atom_set(model) -> Optional["Topology"]:
    """The object whose identity is the version of ``model``'s atom set.

    A context's topology is replaced, never edited, on every change of the atoms
    (:meth:`ModelContext.replace_atoms`, a load), while the model and the context
    stay the same objects. State built over a model's atoms -- row indices, per-atom
    tables, a mask of the cell -- is therefore keyed on it with
    :class:`~torchref.utils.caching.IdentityKey`, and nobody who changes the atom
    set has an invalidation to remember.

    Parameters
    ----------
    model : Model
        Any model. One without a single context (a collection of models) has no
        one atom set and gives None.

    Returns
    -------
    Topology or None
        ``model.ctx.topology``, or None before a structure is loaded.
    """
    return getattr(getattr(model, "ctx", None), "topology", None)


def _copy_links(links):
    """An independent copy of a reader's LINK records (a DataFrame or a sequence)."""
    if links is None:
        return None
    return links.copy() if hasattr(links, "copy") else list(links)


def own_spacegroup(value, dtype: torch.dtype, device) -> Optional["SpaceGroup"]:
    """A space group owned by the caller, on ``device`` and in ``dtype``.

    An incoming :class:`~torchref.symmetry.spacegroup.SpaceGroup` is copied, not shared,
    because ``.to()`` moves in place and would otherwise relocate the caller's object.

    Parameters
    ----------
    value : SpaceGroup, gemmi.SpaceGroup, str, int or None
        Anything :class:`~torchref.symmetry.spacegroup.SpaceGroup` accepts.
    dtype : torch.dtype
    device : torch.device

    Returns
    -------
    SpaceGroup or None
    """
    from torchref.symmetry import SpaceGroup

    if value is None:
        return None
    if isinstance(value, SpaceGroup):
        return value.copy().to(device=device, dtype=dtype)
    # SpaceGroup falls back to the global default device otherwise, which would plant
    # accelerator-resident matrices on a CPU-pinned model.
    return SpaceGroup(value, dtype=dtype, device=device)


#: Columns of an atom table that are parameter values rather than identity.
_U_COLUMNS = ("u11", "u22", "u33", "u12", "u13", "u23")


@dataclass(eq=False)
class AtomValues:
    """Starting values for the parameter wrappers, one row per atom.

    Parameters
    ----------
    xyz : numpy.ndarray
        Cartesian coordinates in Å, shape ``(N, 3)``.
    b : numpy.ndarray
        Isotropic B-factors in Å², shape ``(N,)``.
    u : numpy.ndarray
        Anisotropic U in Å², shape ``(N, 6)`` as ``u11 u22 u33 u12 u13 u23``; NaN for
        isotropic atoms.
    occupancy : numpy.ndarray
        Occupancies, shape ``(N,)``.
    aniso : numpy.ndarray
        True for atoms carrying an ANISOU record, shape ``(N,)``.
    """

    xyz: np.ndarray
    b: np.ndarray
    u: np.ndarray
    occupancy: np.ndarray
    aniso: np.ndarray

    @classmethod
    def from_table(cls, pdb: "pandas.DataFrame") -> "AtomValues":
        """The value columns of an atom table; missing ANISOU columns read as NaN."""
        n = len(pdb)
        u = np.full((n, 6), np.nan)
        for i, column in enumerate(_U_COLUMNS):
            if column in pdb.columns:
                u[:, i] = pdb[column].to_numpy(dtype=np.float64)
        aniso = (
            pdb["anisou_flag"].to_numpy(dtype=bool)
            if "anisou_flag" in pdb.columns
            else np.zeros(n, dtype=bool)
        )
        return cls(
            xyz=pdb[["x", "y", "z"]].to_numpy(dtype=np.float64),
            b=pdb["tempfactor"].to_numpy(dtype=np.float64),
            u=u,
            occupancy=pdb["occupancy"].to_numpy(dtype=np.float64),
            aniso=aniso,
        )

    def __len__(self) -> int:
        return len(self.b)

    def concat(self, other: "AtomValues") -> "AtomValues":
        """These atoms' values followed by ``other``'s."""
        return AtomValues(
            xyz=np.concatenate([self.xyz, other.xyz]),
            b=np.concatenate([self.b, other.b]),
            u=np.concatenate([self.u, other.u]),
            occupancy=np.concatenate([self.occupancy, other.occupancy]),
            aniso=np.concatenate([self.aniso, other.aniso]),
        )

    def gather(self, rows: np.ndarray) -> "AtomValues":
        """Values for the atoms ``rows`` names, in that order; rows may repeat."""
        rows = np.asarray(rows, dtype=np.int64)
        return AtomValues(
            xyz=self.xyz[rows].copy(),
            b=self.b[rows].copy(),
            u=self.u[rows].copy(),
            occupancy=self.occupancy[rows].copy(),
            aniso=self.aniso[rows].copy(),
        )


@dataclass(eq=False, repr=False)
class ModelContext(DeviceMixin):
    """Crystallographic context, atom bookkeeping and provenance for one model.

    Parameters
    ----------
    cell : Cell or None
        Unit cell, or None before a structure is loaded.
    spacegroup : SpaceGroup or None
        Space group, or None before a structure is loaded.
    topology : Topology or None
        Atom identity -- names, elements, altlocs, residues, chains, record types --
        as a node-only topology (no edges). Replaced, never edited, when the atom set
        changes.
    links : list or None
        Link records from the reader, used to build inter-residue restraints.
    altloc_pairs : list
        Index groups of alternative conformations, one tuple of index tensors per
        residue with more than one conformation; rebuilt by :meth:`register_altlocs`.
    input_file : str or None
        Path the structure was loaded from.
    z_value : int or None
        The CRYST1 Z of the input file, written back unchanged.
    cif_path : str or list of str or None
        Restraint dictionary path(s). Change it with :meth:`set_cif_path`, which drops
        restraints built over the old dictionaries.
    hydrogens : {"keep", "add", "strip"}, default "keep"
        What :meth:`from_atoms` does with the input's hydrogens: keep what the file
        has, additionally generate the ones the monomer templates name and the file
        lacks (waters included), or remove them all.
    hydrogen_mode : {"atoms", "riding"}, default "atoms"
        How hydrogen rows are parametrised: as ordinary refinable atoms, or riding on
        their parent heavy atoms (rebuilt from them every forward, not refined).
        ``"riding"`` with ``hydrogens="strip"`` raises ``ValueError``: there is
        nothing left to ride.
    hydrogens_in_xray : bool, default True
        Whether hydrogens enter the structure-factor calculation. Restraints and the
        non-bonded term see them either way; the bulk-solvent mask never does.
    peptide_links : {"distance", "sequence"}, default "distance"
        How the restraint build finds peptide bonds: between sequence-adjacent
        residues whose C and N lie within 2 Å, or between every sequence-adjacent pair
        of peptide residues whatever the coordinates say. ``"sequence"`` is what
        :meth:`from_sequence` sets, and bridges a chain break that the numbering does
        not show. Change it, or ``disulfides``, on a context that already has
        restraints and they must be reset to None to rebuild.
    disulfides : {"detect", "open"}, default "detect"
        ``"detect"`` bonds cysteines whose SG lie within 2.5 Å when the restraints are
        built. ``"open"`` bonds none: every pair of cysteine sulfurs may instead
        approach to the disulfide bond length without repulsion, so a bridge closes
        where the data put the sulfurs together -- unrestrained, hence less precisely
        than a detected one. A thiol hydrogen carried as an atom still repels, and
        keeps its sulfur out of a bridge.
    hydrogens_generated : bool, default False
        Whether TorchRef completed this atom set's hydrogens: set by ``hydrogens="add"``,
        kept by contexts derived from this one (which never generate again) and by
        checkpoints, cleared when hydrogens are stripped. A new atom table read by
        :meth:`from_atoms` starts without it.
    initialized : bool, default False
        Whether a structure has been loaded. ``if model:`` tests this.
    restraints : Restraints or None
        Geometry restraints over ``topology``, or None until :meth:`build_restraints`
        runs.
        Reset to None whenever the atom table or ``cif_path`` changes; read them
        through ``Model.restraints``, which builds on first access.

    Notes
    -----
    Deliberately does **not** carry the device or float dtype. Those are live
    :class:`~torchref.utils.device_mixin.DeviceMixin` trackers that the traversal
    rewrites in place on the object that owns the tensors, so they stay on the model
    rather than becoming a second source of truth here.

    Holds no refinable parameters, so this is a dataclass rather than an
    ``nn.Module``.
    """

    cell: Optional["Cell"] = None
    spacegroup: Optional["SpaceGroup"] = None
    topology: Optional["Topology"] = None
    links: Optional[List[Any]] = None
    altloc_pairs: List[Any] = field(default_factory=list)
    input_file: Optional[str] = None
    z_value: Optional[int] = None
    cif_path: Optional[Any] = None
    hydrogens: str = "keep"
    hydrogen_mode: str = "atoms"
    hydrogens_in_xray: bool = True
    peptide_links: str = "distance"
    disulfides: str = "detect"
    hydrogens_generated: bool = False
    initialized: bool = False
    restraints: Optional["Restraints"] = None

    def __post_init__(self) -> None:
        from torchref.topology.residue_graph import check_link_modes

        check_hydrogen_policy(self.hydrogens, self.hydrogen_mode)
        check_link_modes(self.peptide_links, self.disulfides)

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def settings(self) -> Dict[str, Any]:
        """The policy fields a context derived from this one inherits.

        Returns
        -------
        dict
            ``cif_path``, ``hydrogens``, ``hydrogen_mode``, ``hydrogens_in_xray``,
            ``input_file``, ``peptide_links`` and ``disulfides``, ready to pass to
            :meth:`from_atoms`.
        """
        return {name: getattr(self, name) for name in _SETTINGS}

    @classmethod
    def from_atoms(
        cls,
        pdb: "pandas.DataFrame",
        cell,
        spacegroup,
        *,
        dtype: torch.dtype,
        device,
        links=None,
        **settings,
    ) -> Tuple["ModelContext", AtomValues]:
        """Settle an atom table and split it into a context and starting values.

        Rows without coordinates, B-factor or occupancy are dropped, the table is split
        into identity (:meth:`Topology.from_table`) and :class:`AtomValues`, the cell
        and space group are built, and the hydrogen policy is applied (see
        :meth:`derive`).

        Parameters
        ----------
        pdb : pandas.DataFrame
            Atom table as read. Not modified.
        cell : Cell or array-like
            ``[a, b, c, alpha, beta, gamma]`` in Å and degrees, or a Cell to copy.
        spacegroup : SpaceGroup, gemmi.SpaceGroup, str or int
        dtype : torch.dtype
            Float dtype of the cell and space-group tensors.
        device : torch.device
            Where the cell and space-group tensors live.
        links : list, optional
            Link records from the reader.
        **settings
            Any of the fields :meth:`settings` returns.

        Returns
        -------
        ctx : ModelContext
            Initialized, with no restraints built yet.
        values : AtomValues
            Starting values, row-aligned with ``ctx.topology``.

        Raises
        ------
        ValueError
            For an invalid hydrogen policy, including ``strip`` with ``riding``, or a
            table whose ``model_num`` column holds more than one model.
        """
        from torchref.symmetry import Cell
        from torchref.topology import Topology

        if "model_num" in pdb.columns:
            models = sorted(int(n) for n in pdb["model_num"].dropna().unique())
            if len(models) > 1:
                raise ValueError(
                    f"The atom table holds model_num {models}, every atom once per "
                    "model, but a Model takes the rows of a single model. Select "
                    "those first, or load an IHM ensemble with "
                    "ModelCollection.from_ihm."
                )
        z_value = getattr(pdb, "attrs", {}).get("z")
        ctx = cls(links=links, z_value=z_value, **settings)
        pdb = pdb.dropna(subset=["x", "y", "z", "tempfactor", "occupancy"])
        pdb = pdb.reset_index(drop=True)
        ctx.cell = Cell(
            cell.data if isinstance(cell, Cell) else cell, dtype=dtype, device=device
        )
        ctx.spacegroup = own_spacegroup(spacegroup, dtype, device)
        ctx.topology = Topology.from_table(pdb)
        values, _ = ctx._settle(AtomValues.from_table(pdb), dtype)
        return ctx, values

    @classmethod
    def from_sequence(
        cls,
        chains: Mapping[str, Union[str, Sequence[str]]],
        cell=None,
        spacegroup=None,
        *,
        dtype: Optional[torch.dtype] = None,
        device=None,
        start: Union[int, Mapping[str, int]] = 1,
        oxt: bool = True,
        b_iso: float = 20.0,
        **settings,
    ) -> Tuple["ModelContext", AtomValues]:
        """Build a context from chains of residues, with no atom table or coordinates.

        The atoms are the heavy atoms of each residue's monomer-library template
        (:meth:`Topology.from_sequence
        <torchref.topology.topology.Topology.from_sequence>`). Nothing about the
        result depends on coordinates: peptide links follow the sequence and
        disulfide bridges are left open, so :meth:`build_restraints` runs before any
        coordinates exist and returns the same graph afterwards.

        Parameters
        ----------
        chains : mapping of str to (str or sequence of str)
            Residues per chain ID, in chain order: one-letter amino-acid codes as a
            string, or residue names as a sequence -- modified residues, waters, ions
            and ligands included, e.g. ``{"A": "MKV", "W": ["HOH"] * 20}``. One entry
            per copy in the asymmetric unit.
        cell : Cell or array-like, optional
            ``[a, b, c, alpha, beta, gamma]`` in Å and degrees, or a Cell to copy.
            None leaves the context without a crystal, which the topology and the
            restraint graph do not need.
        spacegroup : SpaceGroup, gemmi.SpaceGroup, str or int, optional
        dtype : torch.dtype, optional
            Float dtype of the cell and space-group tensors; the configured float
            dtype by default.
        device : torch.device, optional
            Where the cell and space-group tensors live; the configured device by
            default.
        start : int or mapping of str to int, default 1
            Number of each chain's first residue, e.g. to match a deposited numbering.
        oxt : bool, default True
            Keep the terminal oxygen of each peptide's last residue.
        b_iso : float, default 20.0
            Isotropic B-factor in Å² every atom starts with.
        **settings
            Any of the fields :meth:`settings` returns. ``peptide_links`` and
            ``disulfides`` default to ``"sequence"`` and ``"open"`` here.

        Returns
        -------
        ctx : ModelContext
            Initialized, with no restraints built yet.
        values : AtomValues
            Row-aligned with ``ctx.topology``: ``b_iso``, full occupancy, isotropic,
            and **NaN coordinates**. Fill ``values.xyz`` in the topology's atom order
            (``ctx.topology.columns()`` names every row) before building a model.

        Raises
        ------
        ValueError
            For ``hydrogens="add"``, which places hydrogens from coordinates:
            hydrogenate the model once it has them. Also for an invalid policy, an
            unknown one-letter code or a residue with no template.
        """
        from torchref.symmetry import Cell
        from torchref.topology import Topology

        settings = {"peptide_links": "sequence", "disulfides": "open", **settings}
        if settings.get("hydrogens") == "add":
            raise ValueError(
                "hydrogens='add' places hydrogens from coordinates, and a sequence "
                "has none. Build with hydrogens='keep', set the coordinates, then "
                "hydrogenate the model."
            )
        dtype = get_float_dtype() if dtype is None else dtype
        device = normalize_device(device)
        ctx = cls(**settings)
        if cell is not None:
            ctx.cell = Cell(
                cell.data if isinstance(cell, Cell) else cell,
                dtype=dtype,
                device=device,
            )
        ctx.spacegroup = own_spacegroup(spacegroup, dtype, device)
        ctx.topology = Topology.from_sequence(
            chains, start=start, oxt=oxt, cif_path=ctx.cif_path
        )
        n = ctx.topology.n_atoms
        values = AtomValues(
            xyz=np.full((n, 3), np.nan),
            b=np.full(n, float(b_iso)),
            u=np.full((n, 6), np.nan),
            occupancy=np.ones(n),
            aniso=np.zeros(n, dtype=bool),
        )
        return ctx, ctx._settle(values, dtype)[0]

    def derive(
        self, topology: "Topology", values: AtomValues, **overrides
    ) -> Tuple["ModelContext", AtomValues]:
        """A new context over ``topology`` in this one's crystal, with its settings.

        The hydrogen policy is applied to the new atoms: ``"strip"`` removes every
        hydrogen, ``"add"`` generates the ones the monomer templates name and the atoms
        lack (waters included), ``"keep"`` leaves them as they are.

        Parameters
        ----------
        topology : Topology
            Identity of the new atom set, node-only.
        values : AtomValues
            Its starting values, row-aligned with ``topology``.
        **overrides
            Settings to change, e.g. ``hydrogens="strip"``.

        Returns
        -------
        ctx : ModelContext
        values : AtomValues
            Row-aligned with ``ctx.topology``, which differs from ``topology`` when the
            policy added or removed atoms.
        """
        ctx = ModelContext(
            cell=self.cell.clone() if self.cell is not None else None,
            spacegroup=self.spacegroup.copy() if self.spacegroup is not None else None,
            links=_copy_links(self.links),
            topology=topology,
            z_value=self.z_value,
            **{
                **self.settings(),
                "hydrogens_generated": self.hydrogens_generated,
                **overrides,
            },
        )
        dtype = get_float_dtype() if self.cell is None else self.cell.dtype
        return ctx, ctx._settle(values, dtype)[0]

    def replace_atoms(
        self,
        topology: "Topology",
        values: AtomValues,
        dtype: torch.dtype,
        added: np.ndarray,
    ) -> Tuple[AtomValues, np.ndarray]:
        """Change this context's atom set in place.

        The crystal, the links and every setting stay, and so does the object: the
        structure-factor engines and the model hold this context by reference. Only
        what describes the atoms is replaced -- the topology, the altloc groups and
        the restraints, which are dropped and rebuilt on next access. The hydrogen
        policy is applied to the ``added`` atoms: ``"add"`` completes the residues they
        are in and generates nothing elsewhere, so hydrogens removed earlier stay
        removed.

        Parameters
        ----------
        topology : Topology
            Identity of the new atom set, node-only, e.g. from
            :meth:`Topology.with_atoms <torchref.topology.topology.Topology.with_atoms>`
            or ``without_atoms``.
        values : AtomValues
            Its starting values, row-aligned with ``topology``.
        dtype : torch.dtype
            Float dtype hydrogens are placed in.
        added : numpy.ndarray
            Boolean mask of the rows of ``topology`` that were not in the old atom
            set, shape ``(N,)``; none are for a removal.

        Returns
        -------
        values : AtomValues
            Row-aligned with the new :attr:`topology`.
        rows : numpy.ndarray
            Row of the ``topology`` passed in that each atom was settled from; a
            generated hydrogen names its parent.
        """
        self.topology = topology
        self.restraints = None
        return self._settle(values, dtype, added)

    def _settle(
        self,
        values: AtomValues,
        dtype: torch.dtype,
        added: Optional[np.ndarray] = None,
    ) -> Tuple[AtomValues, np.ndarray]:
        """Apply the hydrogen policy to ``topology`` and ``values``; finish up.

        ``added`` marks the atoms new to an existing set, whose residues are the ones
        to complete with hydrogens; None completes every residue.

        Returns the settled values and, per settled atom, the row of the incoming
        ``topology`` it came from (the parent, for a generated hydrogen).
        """
        rows = np.arange(len(values), dtype=np.int64)
        if self.hydrogens == "strip":
            keep = ~self.topology.atoms.is_hydrogen.cpu().numpy()
            if not keep.all():
                rows = np.nonzero(keep)[0]
                self.topology = self.topology.gather(rows)
                values = values.gather(rows)
        applies = added is None or bool(added.any())
        if self.hydrogens == "add" and applies:
            values, source = self._add_missing_hydrogens(values, dtype, added)
            rows = rows[source]
        if self.hydrogens != "keep" and applies:
            self.hydrogens_generated = self.hydrogens == "add"
        self.register_altlocs()
        self.initialized = True
        return values, rows

    def _add_missing_hydrogens(
        self, values: AtomValues, dtype: torch.dtype, added: Optional[np.ndarray]
    ) -> Tuple[AtomValues, np.ndarray]:
        """Top up the hydrogens the atoms are missing.

        In every residue, or with ``added`` (a boolean mask over the atoms) in the
        residues that hold a marked atom.

        Returns the extended values and the row of the incoming atoms each one was
        gathered from (its parent, for a new hydrogen).

        Per parent, not per file: a structure deposited with some hydrogens gets the
        rest, because the plan only ever proposes a hydrogen the template names and the
        atoms do not have (1AK5 arrives with 675 of roughly 2500). A new hydrogen takes
        its parent's occupancy and B-factor, and is isotropic.

        Costs a restraint build without the pair list, because the plan needs the
        connected topology; it is discarded afterwards.
        """
        from torchref.topology.hydrogens import optimise_free_torsions, plan_hydrogens

        xyz = torch.tensor(values.xyz, dtype=dtype)
        with quiet():
            restraints = self.build_restraints(xyz, nonbonded=False)
        touched = None
        if added is not None:
            residue_of = self.topology.atoms.residue_of.cpu().numpy()
            touched = np.zeros(self.topology.residues.n_residues, dtype=bool)
            touched[residue_of[added]] = True
        plan = plan_hydrogens(
            restraints.topology, restraints.cif_dict, xyz, only=touched
        )
        if restraints.missing_residues:
            log.warning(
                "No restraint dictionary for "
                f"{sorted(restraints.missing_residues)}: not hydrogenated. Pass one "
                "with cif_path / --cif."
            )
        if plan.n_hydrogens == 0:
            return values, np.arange(len(values), dtype=np.int64)
        optimise_free_torsions(plan, restraints.topology, xyz)
        self.topology, source, _, plan_rows = self.topology.with_hydrogens(plan)
        values = values.gather(source)
        values.xyz[plan_rows] = np.asarray(plan.position, dtype=np.float64)
        values.u[plan_rows] = np.nan
        values.aniso[plan_rows] = False
        log.info(f"Generated {plan.n_hydrogens} hydrogens")
        return values, source

    @property
    def n_atoms(self) -> int:
        """Number of atoms; 0 before a structure is loaded."""
        return 0 if self.topology is None else self.topology.n_atoms

    def set_cif_path(self, cif_path) -> None:
        """Replace the restraint dictionary path and drop restraints built over it.

        Parameters
        ----------
        cif_path : str or list of str or None
            Restraint dictionary file(s).
        """
        self.cif_path = cif_path
        self.restraints = None

    def build_restraints(
        self, xyz: Optional[torch.Tensor] = None, *, nonbonded: bool = True
    ) -> "Restraints":
        """Build restraints over :attr:`topology` and store them on :attr:`restraints`.

        Parameters
        ----------
        xyz : torch.Tensor, optional
            Current Cartesian coordinates in Å, shape ``(n_atoms, 3)``, from the
            model's ``xyz`` wrapper. The restraints land on its device. May be left
            out once :attr:`peptide_links` is ``"sequence"`` and :attr:`disulfides`
            is ``"open"``: the result then holds the graph and its ideal values on
            the CPU, has no non-bonded pair list, and is **not** stored.
        nonbonded : bool, default True
            Build the non-bonded pair list. False is for a throwaway build that needs
            only the topology, and is then **not** stored.

        Returns
        -------
        Restraints

        Raises
        ------
        ValueError
            Without ``xyz`` while either link mode still reads coordinates.
        """
        from torchref.topology.restraints import Restraints

        nonbonded = nonbonded and xyz is not None
        restraints = Restraints(
            topology=self.topology,
            cif_path=self.cif_path,
            xyz=None if xyz is None else xyz.detach(),
            cell=self.cell,
            spacegroup=self.spacegroup,
            links=self.links,
            nonbonded=nonbonded,
            peptide_links=self.peptide_links,
            disulfides=self.disulfides,
        )
        if nonbonded:
            self.restraints = restraints
        return restraints

    # ------------------------------------------------------------------
    # Identity queries
    # ------------------------------------------------------------------

    def _residue_parts(self) -> List[Tuple[int, Dict[Tuple[str, str], List[int]]]]:
        """Each residue's atom rows, split by ``(resname, altloc)``, in a fixed order.

        A residue is a topology residue, ``(chain, resseq, icode)``, the identity the
        restraints use: 100 and 100A are two residues, while alternates with different
        residue names at one position (microheterogeneity) are parts of one. Residues
        are sorted by ``(resname, resseq, chain, icode)`` and parts by
        ``(resname, altloc)``, so occupancy groups are numbered the same whatever
        order the file lists its residues in. A blank altloc is ``" "``.
        """
        residues = self.topology.residues
        resname = self.topology.columns()["resname"]
        altloc = self.topology.atoms.altloc
        order = sorted(
            range(residues.n_residues),
            key=lambda r: (
                str(residues.resname[r]),
                int(residues.resseq[r]),
                str(residues.chain[r]),
                str(residues.icode[r]),
            ),
        )
        out = []
        for residue in order:
            parts: Dict[Tuple[str, str], List[int]] = {}
            for row in residues.atom_rows(residue):
                parts.setdefault((str(resname[row]), str(altloc[row])), []).append(row)
            out.append((residue, {key: parts[key] for key in sorted(parts)}))
        return out

    @staticmethod
    def _conformers(parts: Dict[Tuple[str, str], List[int]]) -> Dict[str, List[int]]:
        """A residue's atom rows per altloc label, or ``{}`` below two labels."""
        rows: Dict[str, List[int]] = {}
        for (_, label), part in parts.items():
            if label != " ":
                rows.setdefault(label, []).extend(part)
        if len(rows) < 2:
            return {}
        return {label: sorted(rows[label]) for label in sorted(rows)}

    def altloc_residues(self) -> List[Tuple[int, List[str], Dict[str, List[int]]]]:
        """The residues that carry more than one conformer.

        Occupancy grouping, :attr:`altloc_pairs` and ``Model.strip_altlocs`` all take
        a residue's conformers from here.

        Returns
        -------
        list of tuple
            ``(residue, labels, rows)`` per topology residue with at least two altloc
            labels, sorted by residue name, then ``resseq``, ``chain`` and ``icode``:
            the residue index in :attr:`topology`, its sorted labels, and each label's
            atom rows in ascending order. A conformer includes every residue name it
            carries; blank-altloc atoms belong to no conformer.
        """
        out = []
        for residue, parts in self._residue_parts():
            rows = self._conformers(parts)
            if rows:
                out.append((residue, list(rows), rows))
        return out

    def occupancy_groups(
        self, initial_occ: torch.Tensor
    ) -> Tuple[torch.Tensor, List[tuple]]:
        """Sharing groups and altloc groups for an
        :class:`~torchref.model.parameter_wrappers.OccupancyTensor` over these atoms.

        Every conformer of a residue with several altlocs is one group, whatever its
        atoms' occupancies, so the sum-to-1 normalization over a residue's conformers
        acts on whole conformers. Every other part of a residue -- its blank-altloc
        atoms, or, in a residue with at most one altloc label, its atoms split by
        residue name and altloc -- is one group when its occupancies agree to within
        0.01 and one group per atom otherwise. No group spans two residues; a starting
        occupancy changes only where the atoms of one group disagree (a conformer's
        atoms, or a part's within the deadband), which collapse to one shared value.
        Which groups are refinable is not decided here but by
        ``Model.set_default_masks`` (occupancy below 0.999).

        Parameters
        ----------
        initial_occ : torch.Tensor
            Occupancies, shape ``(n_atoms,)``.

        Returns
        -------
        sharing_groups : torch.Tensor
            Group index per atom, shape ``(n_atoms,)``, contiguous from 0: the
            conformers first, then the other parts, both in the residue order of
            :meth:`altloc_residues`.
        altloc_groups : list of tuple
            Per residue with several conformers, the atom rows of each conformer.

        Raises
        ------
        ValueError
            If ``initial_occ`` does not hold one value per atom.
        """
        n_atoms = len(initial_occ)
        if n_atoms != self.n_atoms:
            raise ValueError(
                f"initial_occ has {n_atoms} values for a context of {self.n_atoms} atoms"
            )
        sharing_groups = torch.full((n_atoms,), -1, dtype=get_int_dtype())
        altloc_groups = []
        others = []
        for _, parts in self._residue_parts():
            conformers = self._conformers(parts)
            if conformers:
                altloc_groups.append(tuple(conformers.values()))
            others.extend(
                part
                for (_, label), part in parts.items()
                if not conformers or label == " "
            )

        n_groups = 0
        for conformers in altloc_groups:
            for rows in conformers:
                sharing_groups[rows] = n_groups
                n_groups += 1
        for rows in others:
            occ = initial_occ[rows]
            if occ.max().item() - occ.min().item() <= 0.01:
                sharing_groups[rows] = n_groups
                n_groups += 1
            else:
                sharing_groups[rows] = torch.arange(
                    n_groups, n_groups + len(rows), dtype=get_int_dtype()
                )
                n_groups += len(rows)

        log.debug("")
        log.debug("Occupancy Setup:")
        log.debug(f"  Total atoms: {n_atoms}")
        log.debug(f"  Collapsed indices: {n_groups}")
        log.debug(f"  Alternative conformation groups: {len(altloc_groups)}")
        log.debug(f"  Compression ratio: {n_atoms / max(n_groups, 1):.2f}x")

        return sharing_groups, altloc_groups

    def register_altlocs(self) -> None:
        """Rebuild :attr:`altloc_pairs` from the topology's altlocs.

        One tuple per residue that has multiple conformations, holding one index tensor
        per conformation (in sorted altloc order), e.g.
        ``[(tensor([100, 101]), tensor([110, 111])), ...]``. Overwrites any previous
        content, so call it after the atom numbering changes.
        """
        self.altloc_pairs = [
            tuple(
                torch.tensor(rows_by_altloc[label], dtype=get_int_dtype())
                for label in labels
            )
            for _, labels, rows_by_altloc in self.altloc_residues()
        ]

    @property
    def chain_sequences(self) -> List[Tuple[str, str]]:
        """Per-chain one-letter sequences, ``[(chain_id, sequence), ...]``.

        Over the residues :func:`~torchref.topology.residue_graph.polymer_type`
        classes as protein or nucleic acid, whatever their record type; numbering gaps
        become ``?`` and unrecognized residues ``X``.
        """
        result = []
        for chain, residues in self._polymer_residues():
            seq_chars = []
            for i, (resseq, _, resname) in enumerate(residues):
                if i > 0:
                    gap = resseq - residues[i - 1][0] - 1
                    if gap > 0:
                        seq_chars.extend(["?"] * gap)
                seq_chars.append(THREE_TO_ONE.get(resname, "X"))
            result.append((chain, "".join(seq_chars)))
        return result

    def _polymer_residues(self) -> List[Tuple[str, List[Tuple[int, str, str]]]]:
        """``(chain, [(resseq, icode, resname), ...])`` over polymer residues.

        Chains in file order, one entry per ``(resseq, icode)``, sorted by ``resseq``
        (stably, so insertion codes keep their file order).
        """
        from torchref.topology.residue_graph import polymer_type

        if self.topology is None:
            return []
        residues = self.topology.residues
        chains: Dict[str, Dict[tuple, Tuple[int, str, str]]] = {}
        for r in np.nonzero(polymer_type(residues.resname) != "")[0]:
            chain, resseq, icode = residues.key(int(r))
            seen = chains.setdefault(chain, {})
            seen.setdefault((resseq, icode), (resseq, icode, str(residues.resname[r])))
        return [
            (chain, sorted(seen.values(), key=lambda item: item[0]))
            for chain, seen in chains.items()
        ]

    def copy(self) -> "ModelContext":
        """An independent copy.

        The topology is copied, the cell and space group are cloned and built restraints
        are copied, so nothing is shared with the original. Cloning the
        space group matters because it is a mutable dataclass: sharing the reference
        would let an edit through one model's context reach every model copied from it.

        Returns
        -------
        ModelContext
            New context sharing no mutable state with this one.
        """
        duplicate = ModelContext(
            cell=self.cell.clone() if self.cell is not None else None,
            spacegroup=(
                self.spacegroup.copy() if self.spacegroup is not None else None
            ),
            topology=self.topology.copy() if self.topology is not None else None,
            links=_copy_links(self.links),
            altloc_pairs=[
                tuple(t.clone() for t in group) for group in self.altloc_pairs
            ],
            initialized=self.initialized,
            z_value=self.z_value,
            hydrogens_generated=self.hydrogens_generated,
            **self.settings(),
        )
        if self.restraints is not None:
            duplicate.restraints = self.restraints.copy()
        return duplicate

    def state(self) -> Dict[str, Any]:
        """What :meth:`from_state` needs besides the atom table, as picklable entries.

        Returns
        -------
        dict
            The cell as a CPU tensor, the space group as its extended Hermann-Mauguin
            symbol (``gemmi.SpaceGroup`` is not picklable), the altloc groups, a copy
            of the link records, :attr:`hydrogens_generated` and the settings. The
            atom table itself is written by the model, which alone has the current values;
            restraints are not saved, they rebuild.
        """
        return {
            "cell": self.cell.data.cpu() if self.cell is not None else None,
            "spacegroup": self.spacegroup.xhm if self.spacegroup else None,
            "initialized": self.initialized,
            "hydrogens_generated": self.hydrogens_generated,
            "altloc_pairs": self.altloc_pairs,
            "links": _copy_links(self.links),
            **self.settings(),
        }

    @classmethod
    def from_state(
        cls, state: Dict[str, Any], *, dtype: torch.dtype, device
    ) -> Tuple["ModelContext", Optional[AtomValues]]:
        """Rebuild a context, and the saved values, from a model state dict.

        Consumes the entries: every key read is popped off ``state``, so what remains is
        for ``load_state_dict``. The saved atom table (``"pdb"``) is split as at
        construction, but taken as saved -- the hydrogen policy is recorded, not
        re-applied. Checkpoints that predate the policy are mapped:
        ``strip_H`` becomes ``hydrogens``, ``"free"`` becomes ``"atoms"``, and a saved
        riding wrapper (an ``xyz.h_row`` entry) implies ``"riding"``.

        Parameters
        ----------
        state : dict
            A model state dict.
        dtype : torch.dtype
            Float dtype for the cell and space group.
        device : torch.device

        Returns
        -------
        ctx : ModelContext
        values : AtomValues or None
            None when the state holds no atoms.
        """
        from torchref.symmetry import Cell
        from torchref.topology import Topology

        hydrogens = state.pop("hydrogens", None)
        strip_h = state.pop("strip_H", True)
        state.pop("add_hydrogens", None)
        if hydrogens is None:
            hydrogens = "strip" if strip_h else "keep"
        mode = state.pop("hydrogen_mode", None)
        if mode not in HYDROGEN_MODES:
            mode = "riding" if state.get("xyz.h_row") is not None else "atoms"
        if hydrogens == "strip" and mode == "riding":
            hydrogens = "keep"

        cell = state.pop("cell", None)
        table = state.pop("pdb", None)
        z_value = None if table is None else getattr(table, "attrs", {}).get("z")
        ctx = cls(
            topology=None if table is None else Topology.from_table(table),
            cell=Cell(cell, dtype=dtype, device=device) if cell is not None else None,
            spacegroup=own_spacegroup(state.pop("spacegroup", None), dtype, device),
            links=state.pop("links", None),
            input_file=state.pop("input_file", None),
            initialized=state.pop("initialized", False),
            cif_path=state.pop("cif_path", None),
            altloc_pairs=state.pop("altloc_pairs", []),
            hydrogens=hydrogens,
            hydrogen_mode=mode,
            hydrogens_in_xray=state.pop("hydrogens_in_xray", True),
            peptide_links=state.pop("peptide_links", "distance"),
            disulfides=state.pop("disulfides", "detect"),
            hydrogens_generated=state.pop("hydrogens_generated", False),
            z_value=z_value,
        )
        return ctx, None if table is None else AtomValues.from_table(table)

    @property
    def crystal_key(self):
        """Value identity of the crystal, or None while cell or space group is unset.

        Returns
        -------
        tuple or None
            ``(cell.key, spacegroup.key)``; hashable, so anything derived from the
            crystal alone can be cached against it.
        """
        if self.cell is None or self.spacegroup is None:
            return None
        return (self.cell.key, self.spacegroup.key)

    def __repr__(self) -> str:
        n_atoms = self.n_atoms
        sg = None if self.spacegroup is None else self.spacegroup.name
        return (
            f"ModelContext(spacegroup={sg!r}, n_atoms={n_atoms}, "
            f"hydrogens={self.hydrogens!r}, hydrogen_mode={self.hydrogen_mode!r}, "
            f"initialized={self.initialized})"
        )


__all__ = [
    "ModelContext",
    "AtomValues",
    "atom_set",
    "HYDROGEN_SOURCES",
    "HYDROGEN_MODES",
    "check_hydrogen_policy",
]
