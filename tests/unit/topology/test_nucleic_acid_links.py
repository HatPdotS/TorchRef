"""Phosphodiester links: DNA and RNA chains are bonded from O3' to the next P.

The strands are built here from the dictionaries' ideal nucleotides, each placed on the
one before it at the library's link geometry; no bundled structure has a nucleic acid.
gemmi's topology over the same dictionaries is the reference for which restraints a
strand carries and what their ideal values are.
"""

from pathlib import Path

import gemmi
import numpy as np
import pytest
import torch

from torchref import PATH_TORCHREF_DATA
from torchref.model import Model, ModelContext
from torchref.refinement.targets.combined import TotalGeometryTarget
from torchref.topology.hydrogens import _kabsch
from torchref.topology.monomer.cif import read_cif

LIBRARY = Path(PATH_TORCHREF_DATA) / "monomer_library"
DNA = ("DA", "DC", "DG", "DT")
RNA = ("A", "C", "G", "U")


def _extend(a, b, c, length, angle, torsion):
    """Point bonded to ``c`` with the given b-c-d angle and a-b-c-d torsion (degrees)."""
    angle, torsion = np.radians([angle, torsion])
    bc = (c - b) / np.linalg.norm(c - b)
    normal = np.cross(b - a, bc)
    normal /= np.linalg.norm(normal)
    side = np.cross(normal, bc)
    return c + length * (
        -np.cos(angle) * bc
        + np.sin(angle) * (np.cos(torsion) * side + np.sin(torsion) * normal)
    )


def _strand(names, five_prime_phosphate=False):
    """A chain of ideal heavy-atom nucleotides joined at the library's link geometry.

    Returns a list of ``(resname, atom names, elements, coordinates)``. The first
    nucleotide keeps its 5' phosphate, with OP3, only if asked to.
    """
    chain = []
    for name in names:
        atoms = read_cif(str(LIBRARY / name[0].lower() / f"{name}.cif"))[name]["atoms"]
        atoms = atoms[atoms["type_symbol"] != "H"]
        at = dict(
            zip(atoms["atom_id"], atoms[["x", "y", "z"]].to_numpy(dtype=np.float64))
        )
        skip = {"OP3"}
        if not chain:
            skip = set() if five_prime_phosphate else {"P", "OP1", "OP2", "OP3"}
        else:
            last = dict(zip(chain[-1][1], chain[-1][3]))
            c4, c3, o3 = (last[k] for k in ("C4'", "C3'", "O3'"))
            p = _extend(c4, c3, o3, 1.607, 121.1, -155.0)
            o5 = _extend(c3, o3, p, 1.599, 100.7, -70.0)
            c5 = _extend(o3, p, o5, 1.42, 119.0, -65.0)
            rotation, shift = _kabsch(
                np.stack([at["P"], at["O5'"], at["C5'"]]), np.stack([p, o5, c5])
            )
            at = {k: rotation @ v + shift for k, v in at.items()}
        kept = [k for k in atoms["atom_id"] if k not in skip]
        elements = atoms.set_index("atom_id")["type_symbol"]
        chain.append((name, kept, [elements[k] for k in kept], [at[k] for k in kept]))
    return chain


def _write(path, chains, records=()):
    """Write ``{(chain ID, first number): strand}`` as PDB, atoms in the given order."""
    lines = ["CRYST1  120.000  120.000  120.000  90.00  90.00  90.00 P 1", *records]
    serial = 0
    for (chain, first), strand in chains.items():
        for number, (resname, names, elements, xyz) in enumerate(strand, start=first):
            for name, element, position in zip(names, elements, xyz):
                serial += 1
                x, y, z = position
                lines.append(
                    f"ATOM  {serial:5d}  {name:<3s} {resname:>3s} {chain}{number:4d}"
                    f"    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {element:>2s}"
                )
    path.write_text("\n".join([*lines, "END"]) + "\n")
    return path


def _load(path, **kwargs):
    return Model(device=torch.device("cpu"), **kwargs).load_pdb(str(path))


def _labels(topology):
    """``(chain, resseq, atom name)`` of every row."""
    columns = topology.columns()
    return list(zip(columns["chain"], columns["resseq"].tolist(), columns["name"]))


def _links(model):
    """Phosphodiester links as ``(resseq, resseq)`` pairs, ascending."""
    residues = model.restraints.topology.residues
    return sorted(
        (int(residues.resseq[a]), int(residues.resseq[b]))
        for a, b in residues.links_of_kind("p")
    )


def _backbone(model):
    """O3' and P rows of every O3'-P bond, ``(L, 2)``."""
    return model.restraints.topology.atoms.bonds.origin("phosphodiester")


def _gemmi_topology(path, hydrogens=gemmi.HydrogenChange.NoChange):
    """gemmi's restraint topology over the bundled dictionaries, and its structure."""
    structure = gemmi.read_structure(str(path))
    structure.setup_entities()
    library = gemmi.MonLib()
    library.read_monomer_cif(str(LIBRARY / "list" / "mon_lib_list.cif"))
    for name in structure[0].get_all_residue_names():
        library.read_monomer_cif(str(LIBRARY / name[0].lower() / f"{name}.cif"))
    topology = gemmi.prepare_topology(structure, library, 0, hydrogens, False)
    return topology, structure


@pytest.mark.unit
@pytest.mark.parametrize("phosphate", [False, True], ids=["5' OH", "5' phosphate"])
@pytest.mark.parametrize("names", [DNA, RNA], ids=["DNA", "RNA"])
def test_a_strand_carries_gemmis_restraints(tmp_path, names, phosphate):
    """Bonds, angles, torsions and planes are gemmi's, atoms, ideals and sigmas alike.

    That covers the link itself and both partners' modified values (the free 3'
    hydroxyl and OP3 terms gone, C3'-O3' and the phosphate retargeted). Two
    differences are deliberate: one sugar-pucker torsion set is kept where gemmi
    lists both, and the linked phosphorus is not a chiral centre.
    """
    path = _write(tmp_path / "strand.pdb", {("A", 1): _strand(names, phosphate)})
    model = _load(path)
    assert _links(model) == [(1, 2), (2, 3), (3, 4)]
    entries = model.restraints.restraints
    labels = _labels(model.restraints.topology)

    reference, structure = _gemmi_topology(path)
    where = {
        atom.serial: (chain.name, residue.seqid.num, atom.name)
        for chain in structure[0]
        for residue in chain
        for atom in residue
    }

    def key(atoms):
        atoms = tuple(atoms)
        return min(atoms, atoms[::-1])

    for edge_type, theirs in (
        ("bond", reference.bonds),
        ("angle", reference.angles),
        ("torsion", reference.torsions),
    ):
        expected = {}
        for item in theirs:
            value = (item.restr.value % 360, item.restr.esd)
            atoms = key(where[atom.serial] for atom in item.atoms)
            expected.setdefault(atoms, []).append(value)
        group = entries[edge_type]["all"]
        found = {}
        for row, value, sigma in zip(
            group["indices"].tolist(),
            group["references"].tolist(),
            group["sigmas"].tolist(),
        ):
            found.setdefault(key(labels[i] for i in row), []).append(
                (value % 360, sigma)
            )
        assert found.keys() == expected.keys(), edge_type
        for atoms, values in found.items():
            assert len(values) == 1, (edge_type, atoms)
            assert any(
                values[0] == pytest.approx(value, abs=2e-3) for value in expected[atoms]
            ), (edge_type, atoms, values, expected[atoms])

    counts = [
        entries[t]["phosphodiester"]["indices"].shape[0]
        for t in ("bond", "angle", "torsion")
    ]
    assert counts == [3, 12, 9]
    assert sum(len(g["indices"]) for g in entries["plane"].values()) == len(
        reference.planes
    )
    centres = [labels[i][2] for i in entries["chiral"]["indices"][:, 0].tolist()]
    assert len(centres) == len(reference.chirs) - 3


@pytest.mark.unit
@pytest.mark.parametrize("names", [DNA, RNA], ids=["DNA", "RNA"])
def test_the_backbone_bond_holds_under_geometry_alone(tmp_path, names):
    """O3'-P is a bond, not a contact: no pair within three bonds across the link is in
    the non-bonded list, and minimising the geometry leaves it at its length."""
    model = _load(_write(tmp_path / "strand.pdb", {("A", 1): _strand(names)}))
    labels = _labels(model.ctx.topology)
    pairs = {
        frozenset((labels[a], labels[b]))
        for a, b in model.restraints.restraints["vdw"]["indices"].tolist()
    }
    # Atoms by the number of bonds between them and their end of the link.
    donors = {"O3'": 0, "C3'": 1, "C4'": 2, "C2'": 2}
    acceptors = {"P": 0, "OP1": 1, "OP2": 1, "O5'": 1, "C5'": 2}
    for i in (1, 2, 3):
        for a, steps in donors.items():
            for b, more in acceptors.items():
                if 1 + steps + more <= 3:
                    pair = frozenset((("A", i, a), ("A", i + 1, b)))
                    assert pair not in pairs, pair

    target = TotalGeometryTarget(model)
    parameters = [p for p in model.xyz.parameters() if p.requires_grad]
    optimizer = torch.optim.LBFGS(
        parameters, max_iter=100, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()
        loss = target()
        loss.backward()
        return loss

    optimizer.step(closure)
    o3, p = _backbone(model).unbind(1)
    lengths = (model.xyz()[o3] - model.xyz()[p]).norm(dim=1).tolist()
    assert lengths == pytest.approx([1.607] * 3, abs=0.02)


@pytest.mark.unit
def test_links_follow_the_distance_not_the_numbers(tmp_path):
    """A strand whose numbers skip stays linked; one whose numbers run on over a break
    does not, and neither a nucleotide nor a phosphate filed after it is joined."""
    strand = _strand(RNA)
    skipping = _write(
        tmp_path / "skip.pdb", {("A", 1): strand[:2], ("A", 90): strand[2:]}
    )
    assert _links(_load(skipping)) == [(1, 2), (2, 90), (90, 91)]

    away = [
        (name, atoms, elements, [x + 12.0 for x in xyz])
        for name, atoms, elements, xyz in strand[2:]
    ]
    broken = _load(_write(tmp_path / "break.pdb", {("A", 1): strand[:2] + away}))
    assert _links(broken) == [(1, 2), (3, 4)]
    keys = broken.restraints.topology.residues.template_key.tolist()
    assert keys == ["A:DEL_HO3p", "C:DEL_OP3", "G:DEL_HO3p", "U:DEL_OP3"]


@pytest.mark.unit
def test_alternative_backbones_are_linked_within_their_conformer(tmp_path):
    """A linkage modelled twice, from O3' to the next O5', has one O3'-P bond per
    conformer with its own angles and torsions, and none from A to B."""
    path = _write(tmp_path / "strand.pdb", {("A", 1): _strand(DNA)})
    split = {(2, "O3'"), (3, "P"), (3, "OP1"), (3, "OP2"), (3, "O5'")}
    lines = []
    for line in path.read_text().splitlines():
        if not line.startswith("ATOM") or (
            (int(line[22:26]), line[12:16].strip()) not in split
        ):
            lines.append(line)
            continue
        moved = f"{float(line[30:38]) + 0.4:8.3f}"
        lines.append(line[:16] + "A" + line[17:54] + "  0.50" + line[60:])
        lines.append(line[:16] + "B" + line[17:30] + moved + line[38:54] + "  0.50")
        lines[-1] += line[60:]
    path.write_text("\n".join(lines) + "\n")
    model = _load(path)
    assert _links(model) == [(1, 2), (2, 3), (3, 4)]

    atoms = model.restraints.topology.atoms
    labels = _labels(model.restraints.topology)
    entries = model.restraints.restraints
    between = {
        kind: [
            row
            for row in entries[kind]["phosphodiester"]["indices"].tolist()
            if {labels[i][1] for i in row} == {2, 3}
        ]
        for kind in ("bond", "angle", "torsion")
    }
    assert [len(rows) for rows in between.values()] == [2, 8, 6]
    for rows in between.values():
        for row in rows:
            assert len({str(atoms.altloc[i]) for i in row} - {" "}) == 1


@pytest.mark.unit
def test_alternative_bases_each_take_the_link(tmp_path):
    """Two bases at one position share the linked backbone: each takes both links'
    modifications, and the shared O3'-P bonds are restrained once."""
    path = _write(tmp_path / "strand.pdb", {("A", 1): _strand(("DA", "DG", "DC"))})
    other = _write(tmp_path / "other.pdb", {("A", 1): _strand(("DA", "DA", "DC"))})

    def is_base(line):
        return int(line[22:26]) == 2 and not {"'", "P"} & set(line[12:16])

    def atoms(source):
        lines = source.read_text().splitlines()
        return [line for line in lines if line.startswith("ATOM")]

    kept = [line for line in atoms(path) if not is_base(line)]
    start = next(i for i, line in enumerate(kept) if int(line[22:26]) == 3)
    bases = [
        f"{line[:16]}{altloc}{line[17:54]}  0.50{line[60:]}"
        for source, altloc in ((path, "A"), (other, "B"))
        for line in atoms(source)
        if is_base(line)
    ]
    crystal = path.read_text().splitlines()[0]
    lines = [crystal, *kept[:start], *bases, *kept[start:], "END"]
    path.write_text("\n".join(lines) + "\n")
    model = _load(path)

    topology = model.restraints.topology
    assert _links(model) == [(1, 2), (2, 3)]
    assert len(_backbone(model)) == 2
    assert {"DA", "DG"} <= set(topology.columns()["resname"].tolist())
    # An identity still on the free nucleotide's template would add its P-O5' length.
    bond = model.restraints.restraints["bond"]["intra"]
    labels = _labels(topology)
    lengths = [
        value
        for (a, b), value in zip(bond["indices"].tolist(), bond["references"].tolist())
        if {labels[a], labels[b]} == {("A", 2, "P"), ("A", 2, "O5'")}
    ]
    assert lengths == pytest.approx([1.599], abs=1e-3)


@pytest.mark.unit
def test_a_linked_o3_takes_no_hydrogen(tmp_path):
    """Generated and riding hydrogens alike: HO3' goes on the 3' end only, and the
    dictionary count a missing hydrogen is measured against says the same."""
    path = _write(tmp_path / "strand.pdb", {("A", 1): _strand(RNA)})
    heavy = _load(path)
    labels = _labels(heavy.restraints.topology)
    counts = heavy.restraints.topology.atoms.implicit_h_count().tolist()
    carried = {label[1]: n for label, n in zip(labels, counts) if label[2] == "O3'"}
    assert carried == {1: 0, 2: 0, 3: 0, 4: 1}
    parents = [labels[i] for i in heavy.restraints.h_topo.h_parent_idx.tolist()]
    assert [label[1] for label in parents if label[2] == "O3'"] == [4]

    filled = _load(path, hydrogens="add")
    ours = {k for k in _labels(filled.ctx.topology) if k[2].startswith("H")}
    _, structure = _gemmi_topology(path, gemmi.HydrogenChange.ReAdd)
    theirs = {
        (chain.name, residue.seqid.num, atom.name)
        for chain in structure[0]
        for residue in chain
        for atom in residue
        if atom.is_hydrogen()
    }
    # gemmi caps a 5' end that has no phosphate with a hydroxyl hydrogen, which the
    # nucleotide's own template does not name.
    assert ours == theirs - {("A", 1, "HO5'")}
    assert _links(filled) == [(1, 2), (2, 3), (3, 4)]


@pytest.mark.unit
def test_a_stretched_link_carries_no_riding_hydrogen(tmp_path):
    """An O3'-P bond stretched to 2.2 Å is still a link, and its O3' still bare."""
    first, second = _strand(("A", "U"))
    ends = [dict(zip(r[1], r[3])) for r in (first, second)]
    direction = ends[1]["P"] - ends[0]["O3'"]
    push = 0.6 * direction / np.linalg.norm(direction)
    second = (*second[:3], [x + push for x in second[3]])
    model = _load(_write(tmp_path / "long.pdb", {("A", 1): [first, second]}))
    assert _links(model) == [(1, 2)]
    labels = _labels(model.restraints.topology)
    parents = [labels[i] for i in model.restraints.h_topo.h_parent_idx.tolist()]
    assert ("A", 1, "O3'") not in parents and ("A", 2, "O3'") in parents


@pytest.mark.unit
@pytest.mark.parametrize("chain", ["A", "B"], ids=["one chain ID", "two chain IDs"])
def test_protein_and_dna_keep_their_own_links(pdb_dir, tmp_path, chain):
    """A strand beside a protein, under its own chain ID or filed after it under the
    same one, gets three links, and the protein's restraints are what they were."""
    protein = [
        line
        for line in (pdb_dir / "3GR5.pdb").read_text().splitlines()
        if line.startswith("ATOM") and int(line[22:26]) < 60
    ]
    xyz = np.array([[float(v[i : i + 8]) for i in (30, 38, 46)] for v in protein])
    strand = [
        (n, a, e, [x + xyz.max(axis=0) + 15.0 for x in position])
        for n, a, e, position in _strand(DNA)
    ]
    alone = tmp_path / "protein.pdb"
    crystal = "CRYST1  120.000  120.000  120.000  90.00  90.00  90.00 P 1"
    alone.write_text("\n".join([crystal, *protein, "END"]) + "\n")
    both = _write(tmp_path / "both.pdb", {(chain, 501): strand}, records=protein)

    reference, model = _load(alone).restraints, _load(both)
    found = model.restraints
    assert _links(model) == [(501, 502), (502, 503), (503, 504)]
    assert (
        found.topology.residues.links_of_kind("TRANS").tolist()
        == reference.topology.residues.links_of_kind("TRANS").tolist()
    )
    for kind in ("bond", "angle", "torsion"):
        assert "phosphodiester" not in reference.restraints[kind]
        for origin, group in reference.restraints[kind].items():
            if origin in ("intra", "all"):
                continue
            for prop, tensor in group.items():
                assert torch.equal(found.restraints[kind][origin][prop], tensor)
    assert found.topology.is_polymer.all()


@pytest.mark.unit
def test_a_link_record_repeating_the_bond_is_dropped(tmp_path):
    """A LINK record for a detected O3'-P bond adds no second bond."""
    record = (
        "LINK         O3'   A A   1                 P     C A   2     1555   1555  1.61"
    )
    path = _write(tmp_path / "strand.pdb", {("A", 1): _strand(RNA)}, records=[record])
    model = _load(path)
    assert len(model.ctx.links) == 1
    bonds = model.restraints.topology.atoms.bonds
    assert "link" not in bonds.origin_bounds
    assert len(_backbone(model)) == 3


@pytest.mark.unit
@pytest.mark.parametrize("names", [DNA, RNA], ids=["DNA", "RNA"])
def test_a_sequence_gives_the_strand_and_its_links(tmp_path, names):
    """From residue names alone: the atoms, bonds, ideals and links are those the
    coordinates give, and OP3 stays on the 5' phosphate only."""
    path = _write(tmp_path / "strand.pdb", {("A", 1): _strand(names, True)})
    model = _load(path)
    ctx, _ = ModelContext.from_sequence({"A": list(names)})
    built, deposited = ctx.topology.columns(), model.ctx.topology.columns()
    for column in ("name", "resname", "resseq", "is_hetatm"):
        np.testing.assert_array_equal(built[column], deposited[column])
    assert built["resseq"][built["name"] == "OP3"].tolist() == [1]

    without = ctx.build_restraints()
    assert without.topology.residues.link_kind.tolist() == ["p"] * 3
    for kind in ("bond", "angle", "torsion"):
        expected = model.restraints.restraints[kind]["phosphodiester"]
        found = without.restraints[kind]["phosphodiester"]
        assert found.keys() == expected.keys()
        for prop in expected:
            assert torch.equal(found[prop], expected[prop]), (kind, prop)


@pytest.mark.unit
def test_a_sequence_links_nucleotides_only_to_nucleotides():
    """A peptide next to a nucleotide in one chain is not joined to it."""
    ctx, _ = ModelContext.from_sequence({"A": ["GLY", "ALA", "DA", "DC", "HOH"]})
    residues = ctx.build_restraints().topology.residues
    links = zip(residues.link_pairs.tolist(), residues.link_kind.tolist())
    assert list(links) == [([0, 1], "TRANS"), ([2, 3], "p")]


@pytest.mark.unit
def test_the_openmm_layout_holds_a_strand_as_one_molecule(tmp_path):
    """The force-field topology takes its O3'-P bonds from the restraints, once each."""
    from torchref.experimental.mm.topology import build_asu_topology

    model = _load(_write(tmp_path / "strand.pdb", {("A", 1): _strand(DNA)}))
    layout = build_asu_topology(model)
    bonds = {tuple(sorted(bond)) for bond in layout.bonds.tolist()}
    assert len(bonds) == len(layout.bonds)
    assert {tuple(sorted(bond)) for bond in _backbone(model).tolist()} <= bonds
    assert layout.n_molecules == 1
