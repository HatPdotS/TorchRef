"""The sequence level of a topology: residues as nodes, links as edges.

A residue node is one instance of a monomer-library template. Its identity is
``(chain, resseq, icode)`` -- the insertion code included, so residues 100 and 100A are
distinct nodes. Edges are the inter-residue links: peptide bonds, phosphodiester bonds,
disulfides, and explicit ``LINK`` records.

Holds no tensors, so this is a plain dataclass; the atom-level tensors live on
:class:`~torchref.topology.atom_graph.AtomGraph`.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from torchref.config import get_int_dtype

#: Residue names treated as water, whichever naming convention the file follows.
WATER_RESNAMES = frozenset(
    {"HOH", "WAT", "DOD", "H2O", "SOL", "TIP", "TIP3", "TIP4"}
)

#: SG-SG separation below which two cysteines are taken to be disulfide-bonded.
DISULFIDE_MAX_DISTANCE = 2.5

#: C(i)-N(i+1) separation below which neighbouring residues are peptide-bonded:
#: the 1.33 Å bond with a 50% margin, the margin gemmi's polymer connectivity uses.
PEPTIDE_MAX_DISTANCE = 2.0

#: O3'(i)-P(i+1) separation below which neighbouring nucleotides are linked: the 1.607 Å
#: bond with the same margin.
PHOSPHODIESTER_MAX_DISTANCE = 2.4

#: Lower bound guarding against an atom being paired with itself through a
#: coordinate duplicate.
DISULFIDE_MIN_DISTANCE = 0.1

#: How peptide and phosphodiester links are found: by C-N and O3'-P distance, or from
#: the sequence alone.
PEPTIDE_LINK_MODES = ("distance", "sequence")

#: What is done about disulfides: bonded where two SG are found within
#: :data:`DISULFIDE_MAX_DISTANCE`, or left open, with no bond and no repulsion down
#: to the bond length.
DISULFIDE_MODES = ("detect", "open")


def check_link_modes(peptide_links: str, disulfides: str) -> None:
    """Raise ``ValueError`` unless both link modes are known.

    Parameters
    ----------
    peptide_links : {"distance", "sequence"}
    disulfides : {"detect", "open"}
    """
    if peptide_links not in PEPTIDE_LINK_MODES:
        raise ValueError(
            f"peptide_links must be one of {PEPTIDE_LINK_MODES}, got {peptide_links!r}"
        )
    if disulfides not in DISULFIDE_MODES:
        raise ValueError(
            f"disulfides must be one of {DISULFIDE_MODES}, got {disulfides!r}"
        )


def _residue_runs(
    chain: np.ndarray, resseq: np.ndarray, icode: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Start and end row of each contiguous ``(chain, resseq, icode)`` run.

    Contiguity is assumed rather than checked, matching the reader's guarantee that a
    structure's atoms arrive grouped by residue. A residue split across two
    non-adjacent runs would become two nodes.

    Returns
    -------
    starts, ends : numpy.ndarray
        Half-open row ranges, shape ``(R,)`` each.
    """
    n = len(chain)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    changed = np.zeros(n, dtype=bool)
    changed[0] = True
    changed[1:] = (
        (chain[1:] != chain[:-1])
        | (resseq[1:] != resseq[:-1])
        | (icode[1:] != icode[:-1])
    )
    starts = np.nonzero(changed)[0].astype(np.int64)
    ends = np.append(starts[1:], n).astype(np.int64)
    return starts, ends


@dataclass
class ResidueGraph:
    """Residues as nodes, inter-residue links as edges.

    Parameters
    ----------
    chain, resseq, icode, resname : numpy.ndarray
        Per-residue identity, shape ``(R,)``.
    atom_start, atom_end : numpy.ndarray
        Half-open row range of each residue's atoms, shape ``(R,)``.
    template_key : numpy.ndarray, optional
        Restraint-dictionary key per residue, shape ``(R,)``. Either the residue name
        or a link-modified variant such as ``'ALA:DEL-HN1+DEL-OXT'``. Defaults to the
        residue name until the graph is connected.
    link_pairs : numpy.ndarray
        Residue index pairs, shape ``(L, 2)``. For a peptide link the first entry
        donates its ``C`` and the second its ``N``; for a phosphodiester link, ``O3'``
        and ``P``.
    link_kind : numpy.ndarray
        Link type per edge, shape ``(L,)``: ``'TRANS'`` (proline links included),
        ``'p'`` (phosphodiester), ``'disulf'`` or ``'LINK'``.
    """

    chain: np.ndarray
    resseq: np.ndarray
    icode: np.ndarray
    resname: np.ndarray
    atom_start: np.ndarray
    atom_end: np.ndarray
    template_key: Optional[np.ndarray] = None
    link_pairs: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.int64)
    )
    link_kind: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype="<U8"))

    def __post_init__(self) -> None:
        if self.template_key is None:
            self.template_key = np.asarray(self.resname, dtype=object).copy()

    @property
    def is_water(self) -> np.ndarray:
        """True for water residues (:data:`WATER_RESNAMES`), shape ``(R,)``."""
        return np.isin(np.char.strip(self.resname.astype(str)), list(WATER_RESNAMES))

    @property
    def n_residues(self) -> int:
        """Number of residue nodes."""
        return len(self.chain)

    def key(self, i: int) -> Tuple[str, int, str]:
        """Identity of residue ``i`` as ``(chain, resseq, icode)``."""
        return (str(self.chain[i]), int(self.resseq[i]), str(self.icode[i]))

    def atom_rows(self, i: int) -> range:
        """Row range of residue ``i``'s atoms."""
        return range(int(self.atom_start[i]), int(self.atom_end[i]))

    def copy(self) -> "ResidueGraph":
        """An independent copy sharing no arrays with this one."""
        return ResidueGraph(
            chain=self.chain.copy(),
            resseq=self.resseq.copy(),
            icode=self.icode.copy(),
            resname=self.resname.copy(),
            template_key=self.template_key.copy(),
            atom_start=self.atom_start.copy(),
            atom_end=self.atom_end.copy(),
            link_pairs=self.link_pairs.copy(),
            link_kind=self.link_kind.copy(),
        )

    def subset(
        self, keep: np.ndarray, atom_start: np.ndarray, atom_end: np.ndarray
    ) -> "ResidueGraph":
        """The residues in ``keep``, with the atom ranges the caller recomputed.

        Parameters
        ----------
        keep : numpy.ndarray
            Boolean mask over residues, shape ``(R,)``.
        atom_start, atom_end : numpy.ndarray
            New half-open atom ranges for the surviving residues, in their order, shape
            ``(R_kept,)``. Passed in rather than derived here because only the caller
            knows how the atoms were renumbered.

        Returns
        -------
        ResidueGraph
            Link edges are kept only where **both** endpoints survive, and reindexed. A
            peptide bond to a residue that is gone is not a peptide bond, and keeping it
            would leave an edge pointing outside the graph.
        """
        remap = np.full(self.n_residues, -1, dtype=np.int64)
        remap[keep] = np.arange(int(keep.sum()), dtype=np.int64)

        if len(self.link_pairs):
            mapped = remap[self.link_pairs]
            survives = (mapped >= 0).all(axis=1)
            link_pairs = mapped[survives]
            link_kind = self.link_kind[survives]
        else:
            link_pairs = np.zeros((0, 2), dtype=np.int64)
            link_kind = np.zeros(0, dtype="<U8")

        return ResidueGraph(
            chain=self.chain[keep],
            resseq=self.resseq[keep],
            icode=self.icode[keep],
            resname=self.resname[keep],
            template_key=self.template_key[keep],
            atom_start=atom_start,
            atom_end=atom_end,
            link_pairs=link_pairs,
            link_kind=link_kind,
        )

    def links_of_kind(self, kind: str) -> np.ndarray:
        """Link edges of one kind, shape ``(L_k, 2)``."""
        if len(self.link_kind) == 0:
            return np.zeros((0, 2), dtype=np.int64)
        return self.link_pairs[self.link_kind == kind]

    def __repr__(self) -> str:
        kinds = (
            {k: int((self.link_kind == k).sum()) for k in np.unique(self.link_kind)}
            if len(self.link_kind)
            else {}
        )
        return f"ResidueGraph(n_residues={self.n_residues}, links={kinds})"


def build_residue_nodes(
    chain: np.ndarray,
    resseq: np.ndarray,
    icode: np.ndarray,
    resname: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Per-residue identity arrays and atom ranges from per-atom columns.

    Returns
    -------
    dict
        ``chain``, ``resseq``, ``icode``, ``resname``, ``atom_start``, ``atom_end``,
        each shape ``(R,)``.
    """
    starts, ends = _residue_runs(chain, resseq, icode)
    return {
        "chain": chain[starts],
        "resseq": resseq[starts],
        "icode": icode[starts],
        "resname": resname[starts],
        "atom_start": starts,
        "atom_end": ends,
    }


def polymer_type(resname: Sequence[str]) -> np.ndarray:
    """Polymer type of each residue name, by its chemical-component type.

    The type is the name's group in the monomer library's component list
    (:func:`~torchref.topology.monomer.cif.read_component_groups`): the peptide groups
    (``peptide``, ``L-peptide``, ``M-peptide``, ``P-peptide`` and the like) are
    ``'protein'``, DNA and RNA ``'nucleic_acid'``, and everything else -- ligands,
    ions, sugars, waters and names the library does not list -- ``''``. Neither the
    record type nor coordinates nor links enter, so a selenomethionine written as
    HETATM is protein, and a CA-only trace or a lone residue is classed as any other.

    Parameters
    ----------
    resname : sequence of str
        Residue names, shape ``(n,)``; surrounding blanks are ignored.

    Returns
    -------
    numpy.ndarray
        ``'protein'``, ``'nucleic_acid'`` or ``''`` per name, shape ``(n,)``.
    """
    from torchref.topology.monomer.cif import read_component_groups

    groups = read_component_groups()
    names, inverse = np.unique(
        np.char.strip(np.asarray(resname, dtype=str)), return_inverse=True
    )
    types = np.full(len(names), "", dtype="<U12")
    for i, name in enumerate(names):
        group = groups.get(name, "").lower()
        if "peptide" in group:
            types[i] = "protein"
        elif "dna" in group or "rna" in group:
            types[i] = "nucleic_acid"
    return types[inverse]


def _chain_links(
    nodes: Dict[str, np.ndarray],
    donor_rows: Sequence[Sequence[int]],
    acceptor_rows: Sequence[Sequence[int]],
    xyz: Optional[torch.Tensor],
    max_distance: float,
    kind: str,
) -> List[Tuple[int, int]]:
    """Pairs of neighbours in a chain joined from a donor atom to an acceptor atom.

    The rules are those :func:`find_peptide_links` documents. ``kind`` is the
    :func:`polymer_type` both residues need when ``xyz`` is None.
    """
    coords = None if xyz is None else xyz.detach().cpu().numpy()
    is_kind = None if xyz is not None else polymer_type(nodes["resname"]) == kind
    by_chain: Dict[str, List[int]] = {}
    for i in range(len(nodes["chain"])):
        by_chain.setdefault(str(nodes["chain"][i]), []).append(i)

    pairs = []
    for members in by_chain.values():
        ordered = sorted(
            members, key=lambda i: (int(nodes["resseq"][i]), str(nodes["icode"][i]))
        )
        neighbours = [
            (a, b)
            for a, b in zip(ordered, ordered[1:])
            if int(nodes["resseq"][b]) - int(nodes["resseq"][a]) in (0, 1)
        ]
        if coords is not None:
            neighbours = dict.fromkeys(neighbours + list(zip(members, members[1:])))
        for a, b in neighbours:
            if len(donor_rows[a]) == 0 or len(acceptor_rows[b]) == 0:
                continue
            if coords is None:
                if is_kind[a] and is_kind[b]:
                    pairs.append((a, b))
                continue
            gap = (
                coords[np.asarray(donor_rows[a])][:, None]
                - coords[np.asarray(acceptor_rows[b])]
            )
            if np.linalg.norm(gap, axis=-1).min() < max_distance:
                pairs.append((a, b))
    return pairs


def find_peptide_links(
    nodes: Dict[str, np.ndarray],
    c_rows: Sequence[Sequence[int]],
    n_rows: Sequence[Sequence[int]],
    xyz: Optional[torch.Tensor],
) -> List[Tuple[int, int]]:
    """Neighbouring residue pairs of a chain carrying a C-N peptide bond.

    With coordinates, the pair carries the bond when a ``C`` of the first lies within
    :data:`PEPTIDE_MAX_DISTANCE` of an ``N`` of the second, whatever either residue's
    record type. Candidates are the residues next to each other in the file, whatever
    their numbers, so a numbering that skips or runs its insertion codes backwards
    (thrombin's 1H to 1A) keeps its bonds; and those next to each other in the
    numbering, for a modified residue filed apart from its chain. The distance is what
    leaves a chain break open, and an amino-acid-like ligand or a water filed after
    the chain unlinked.

    Without coordinates the numbering decides: residues are neighbours when they
    follow each other in their chain's ``(resseq, icode)`` ordering **and** either
    share a ``resseq`` -- an insertion-code step such as 100 to 100A -- or differ by
    exactly one. The pair carries the bond when both residues are peptides by their
    chemical-component type (:func:`polymer_type`), so the result cannot change with
    the quality of a set of coordinates. A chain break then has to show in the
    numbering.

    Parameters
    ----------
    nodes : dict
        Output of :func:`build_residue_nodes`.
    c_rows, n_rows : sequence of sequence of int
        Per residue, the rows of its atoms named ``C`` and ``N`` (one per altloc
        conformer that has its own).
    xyz : torch.Tensor or None
        Cartesian coordinates in Å, shape ``(N, 3)``; None links by sequence.

    Returns
    -------
    list of tuple of int
        ``(residue donating C, residue donating N)`` pairs.
    """
    return _chain_links(nodes, c_rows, n_rows, xyz, PEPTIDE_MAX_DISTANCE, "protein")


def find_phosphodiester_links(
    nodes: Dict[str, np.ndarray],
    o3_rows: Sequence[Sequence[int]],
    p_rows: Sequence[Sequence[int]],
    xyz: Optional[torch.Tensor],
) -> List[Tuple[int, int]]:
    """Neighbouring residue pairs of a chain carrying an O3'-P phosphodiester bond.

    Neighbours are found as :func:`find_peptide_links` finds them. With coordinates the
    pair is linked when an ``O3'`` of the first lies within
    :data:`PHOSPHODIESTER_MAX_DISTANCE` of a ``P`` of the second; without, when both
    residues are nucleotides by their chemical-component type.

    Parameters
    ----------
    nodes : dict
        Output of :func:`build_residue_nodes`.
    o3_rows, p_rows : sequence of sequence of int
        Per residue, the rows of its atoms named ``O3'`` and ``P``. A 5' residue
        without a phosphate has no ``P`` and accepts no link.
    xyz : torch.Tensor or None
        Cartesian coordinates in Å, shape ``(N, 3)``; None links by sequence.

    Returns
    -------
    list of tuple of int
        ``(residue donating O3', residue donating P)`` pairs.
    """
    return _chain_links(
        nodes, o3_rows, p_rows, xyz, PHOSPHODIESTER_MAX_DISTANCE, "nucleic_acid"
    )


def find_disulfide_links(
    sg_rows: Sequence[int],
    residue_of_row: Dict[int, int],
    xyz: torch.Tensor,
    altloc: Optional[Sequence[str]] = None,
) -> List[Tuple[int, int]]:
    """``SG`` atom pairs within :data:`DISULFIDE_MAX_DISTANCE` in different residues.

    Pairing is per **atom**, not per residue, because a cysteine modelled in two
    alternative conformations carries two ``SG`` atoms and each can form its own bond.
    Pairing per residue would keep only one of them. Two ``SG`` atoms of the same
    residue -- its own alternative conformers -- are within bonding distance of each
    other and are excluded by the differing-residue test.

    A bond joins one state of the model, so an ``SG`` in conformer ``A`` pairs only
    with an ``SG`` in conformer ``A`` or one without an altloc. Conformer ``A`` of one
    cysteine and conformer ``B`` of its partner are often within bonding distance of
    each other too, and restraining that pair would pull the two conformers together.

    Parameters
    ----------
    sg_rows : sequence of int
        Atom rows of every ``SG`` under consideration.
    residue_of_row : dict
        ``{atom row: residue index}`` for those rows.
    xyz : torch.Tensor
        Cartesian coordinates, shape ``(N, 3)``.
    altloc : sequence of str, optional
        Per-atom altloc labels indexed by row, ``' '`` (or empty) for an atom in no
        alternative conformation. Omitted, every pair is taken to share a state.

    Returns
    -------
    list of tuple of int
        Atom-row pairs, lower row first, ascending.
    """
    rows = list(sg_rows)
    if len(rows) < 2:
        return []
    idx = torch.as_tensor(rows, dtype=get_int_dtype(), device=xyz.device)
    dist = torch.cdist(xyz[idx], xyz[idx])
    close = (dist > DISULFIDE_MIN_DISTANCE) & (dist < DISULFIDE_MAX_DISTANCE)

    a, b = torch.triu_indices(len(rows), len(rows), offset=1, device=xyz.device)
    hit = close[a, b]
    pairs = []
    for i, j in zip(a[hit].cpu().tolist(), b[hit].cpu().tolist()):
        row_i, row_j = rows[i], rows[j]
        if residue_of_row[row_i] == residue_of_row[row_j]:
            continue
        if altloc is not None:
            alt_i, alt_j = str(altloc[row_i]).strip(), str(altloc[row_j]).strip()
            if alt_i and alt_j and alt_i != alt_j:
                continue
        pairs.append((row_i, row_j))
    return pairs


__all__ = [
    "ResidueGraph",
    "build_residue_nodes",
    "polymer_type",
    "find_peptide_links",
    "find_phosphodiester_links",
    "find_disulfide_links",
    "check_link_modes",
    "PEPTIDE_LINK_MODES",
    "DISULFIDE_MODES",
    "DISULFIDE_MAX_DISTANCE",
    "DISULFIDE_MIN_DISTANCE",
    "PEPTIDE_MAX_DISTANCE",
    "PHOSPHODIESTER_MAX_DISTANCE",
    "WATER_RESNAMES",
]
