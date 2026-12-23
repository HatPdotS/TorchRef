"""Residue names longer than three characters, such as the CCD codes A1ABC.

mmCIF holds them whole. A PDB record has three columns, so the writer uses the short
names gemmi would (``~BC``) and records the full code in a HETNAM record, columns
72-79, from which gemmi and the PDB reader restore it.
"""

import gemmi
import pytest

from torchref.io import pdb
from torchref.io.metadata import RefinementMetadata
from torchref.model.model import Model

#: Alike in their first three and in their last two characters.
LIGANDS = ("A1ABC", "A1BBC")


@pytest.fixture(autouse=True)
def no_dictionary_lookup(monkeypatch):
    """The invented ligands have no dictionary; keep the writers from fetching one."""
    monkeypatch.setattr(Model, "connections", lambda self: [])


@pytest.fixture
def ligand_cif(cif_dir, tmp_path):
    """3GR5 with its first two waters renamed to :data:`LIGANDS`, in mmCIF."""
    st = gemmi.read_structure(str(cif_dir / "3GR5.cif"))
    waters = [res for chain in st[0] for res in chain if res.name == "HOH"]
    for residue, name in zip(waters, LIGANDS):
        residue.name = name
    path = tmp_path / "ligands.cif"
    st.make_mmcif_document().write_file(str(path))
    return path


def _names(path):
    return [res.name for chain in gemmi.read_structure(str(path))[0] for res in chain]


def _hetatm_names(path):
    lines = path.read_text().splitlines()
    return {line[17:20] for line in lines if line.startswith("HETATM")} - {"HOH", "SO4"}


@pytest.mark.unit
def test_mmcif_output_keeps_the_full_name(ligand_cif, tmp_path):
    out = tmp_path / "out.cif"
    Model().load_cif(str(ligand_cif)).write_cif(str(out))
    assert _names(out) == _names(ligand_cif)


@pytest.mark.unit
def test_pdb_output_is_unambiguous_and_restores_the_full_name(
    ligand_cif, tmp_path, caplog
):
    out = tmp_path / "out.pdb"
    Model().load_cif(str(ligand_cif)).write_pdb(str(out))

    assert "A1ABC as ~BC" in caplog.text and "A1BBC as ~00" in caplog.text
    assert _hetatm_names(out) == {"~BC", "~00"}
    atoms = [
        line
        for line in out.read_text().splitlines()
        if line.startswith(("ATOM", "HETATM"))
    ]
    assert {len(line) for line in atoms} == {80}
    assert _names(out) == _names(ligand_cif)

    model = Model().load_pdb(str(out))
    assert set(LIGANDS) <= set(model.ctx.topology.residues.resname.tolist())


@pytest.mark.unit
def test_full_names_survive_a_second_pdb_round_trip(ligand_cif, tmp_path):
    """HETNAM records carried over from the input do not pile up."""
    first, second = tmp_path / "first.pdb", tmp_path / "second.pdb"
    Model().load_cif(str(ligand_cif)).write_pdb(str(first))
    metadata = RefinementMetadata.from_pdb_file(str(first))
    Model().load_pdb(str(first)).write_pdb(str(second), metadata=metadata)

    assert _names(second) == _names(ligand_cif)
    hetnam = [
        line for line in second.read_text().splitlines() if line.startswith("HETNAM")
    ]
    assert len(hetnam) == 2


@pytest.mark.unit
def test_multi_model_output_uses_one_name_per_residue(ligand_cif, tmp_path):
    table = Model().load_cif(str(ligand_cif)).to_dataframe()
    out = tmp_path / "multi.pdb"
    pdb.write_multi_model([table[table["resname"] != "A1ABC"], table], str(out))

    st = gemmi.read_structure(str(out))
    assert "A1ABC" not in {res.name for chain in st[0] for res in chain}
    assert set(LIGANDS) <= {res.name for chain in st[1] for res in chain}


@pytest.mark.unit
def test_link_records_name_the_same_residue_as_the_atoms(ligand_cif, tmp_path):
    table = Model().load_cif(str(ligand_cif)).to_dataframe()
    rows = [int((table["resname"] == name).to_numpy().argmax()) for name in LIGANDS]
    out = tmp_path / "linked.pdb"
    pdb.write(table, str(out), connections=[(*rows, "covale")])

    link = pdb.read(str(out)).links.iloc[0]
    assert (link["resname1"], link["resname2"]) == LIGANDS
    assert (link["chainid1"], link["resseq1"]) == tuple(
        table.loc[rows[0], ["chainid", "resseq"]]
    )
