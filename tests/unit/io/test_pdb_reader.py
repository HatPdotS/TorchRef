"""PDB records and fields through load_as_dataframe and write, on deposited files."""

import gemmi
import pytest

from torchref.io import pdb
from torchref.model.model import Model

ATOM_RECORDS = ("ATOM", "HETATM", "ANISOU")


def _write_edited(pdb_dir, tmp_path, edit):
    """Write 1DAW.pdb with ``edit`` applied to each line; drop lines it maps to None."""
    lines = (pdb_dir / "1DAW.pdb").read_text().splitlines()
    edited = [e for e in (edit(line) for line in lines) if e is not None]
    path = tmp_path / "edited.pdb"
    path.write_text("\n".join(edited) + "\n")
    return str(path)


@pytest.mark.unit
def test_blank_element_columns_raise(pdb_dir, tmp_path):
    path = _write_edited(
        pdb_dir,
        tmp_path,
        lambda line: line[:76] if line.startswith(ATOM_RECORDS) else line,
    )
    with pytest.raises(ValueError, match="no element in columns 77-78"):
        pdb.load_as_dataframe(path)


@pytest.mark.unit
def test_last_atom_is_read_without_an_end_record(pdb_dir, tmp_path):
    path = _write_edited(
        pdb_dir,
        tmp_path,
        lambda line: line if line.startswith(("CRYST1", "ATOM", "HETATM")) else None,
    )
    assert len(pdb.load_as_dataframe(path)) == 3051


@pytest.mark.unit
def test_models_are_numbered(pdb_dir, tmp_path):
    single = pdb.load_as_dataframe(str(pdb_dir / "1DAW.pdb"))
    path = str(tmp_path / "two_models.pdb")
    pdb.write_multi_model([single, single], path)

    both = pdb.load_as_dataframe(path)

    assert set(single["model_num"]) == {1}
    assert both.groupby("model_num").size().to_dict() == {1: 3051, 2: 3051}


@pytest.mark.unit
def test_anisou_records_match_atoms_of_their_own_model(pdb_dir, tmp_path):
    lines = (pdb_dir / "7L84.pdb").read_text().splitlines()
    atoms = [line for line in lines if line.startswith(ATOM_RECORDS)]
    header = [line for line in lines if line.startswith("CRYST1")]
    models = [[f"MODEL     {n:>4}", *atoms, "ENDMDL"] for n in (1, 2)]
    path = tmp_path / "two_models.pdb"
    path.write_text("\n".join(header + models[0] + models[1] + ["END"]) + "\n")

    table = pdb.load_as_dataframe(str(path))

    assert len(table) == 2 * 2305
    assert table.groupby("model_num").size().to_dict() == {1: 2305, 2: 2305}
    assert table.groupby("model_num")["anisou_flag"].sum().to_dict() == {
        1: 1209,
        2: 1209,
    }


@pytest.mark.unit
def test_anisou_fields_are_read_over_all_seven_columns(pdb_dir, tmp_path):
    table = pdb.load_as_dataframe(str(pdb_dir / "4BX9.pdb"))
    atom = table.index[table["anisou_flag"]][0]
    # -10 and -12.3456 Å² fill their 7-column fields: '-100000', '-123456'.
    table.loc[atom, ["u12", "u13"]] = [-10.0, -12.3456]
    path = str(tmp_path / "wide_anisou.pdb")
    pdb.write(table, path)

    u = ["u11", "u22", "u33", "u12", "u13", "u23"]
    back = pdb.load_as_dataframe(path)
    assert back.loc[atom, u].tolist() == table.loc[atom, u].tolist()


#: 1DAW's last atom record, a water.
LAST_ATOM = "HETATM 3052 "


@pytest.mark.unit
@pytest.mark.parametrize(
    "serial, resseq, expected",
    [("A0000", "A000", (100000, 10000)), ("*****", " 634", (3051, 634))],
    ids=["hybrid-36", "unparsable-serial"],
)
def test_overflowing_serials_and_residue_numbers_are_read(
    pdb_dir, tmp_path, serial, resseq, expected
):
    path = _write_edited(
        pdb_dir,
        tmp_path,
        lambda line: (
            line[:6] + serial + line[11:22] + resseq + line[26:]
            if line.startswith(LAST_ATOM)
            else line
        ),
    )
    table = pdb.load_as_dataframe(path)
    assert tuple(table[["serial", "resseq"]].iloc[-1]) == expected


@pytest.mark.unit
def test_overflowing_serials_and_residue_numbers_are_written_in_hybrid_36(
    pdb_dir, tmp_path
):
    table = pdb.load_as_dataframe(str(pdb_dir / "1DAW.pdb"))
    table.loc[table.index[-1], ["serial", "resseq"]] = [100000, 10000]
    path = str(tmp_path / "large.pdb")
    pdb.write(table, path)

    with open(path) as f:
        last = [line for line in f if line.startswith(("ATOM", "HETATM"))][-1]
    assert (last[6:11], last[22:26]) == ("A0000", "A000")
    back = pdb.load_as_dataframe(path)
    assert tuple(back[["serial", "resseq"]].iloc[-1]) == (100000, 10000)
    water = gemmi.read_structure(path)[0][-1][-1]
    assert (water[0].serial, water.seqid.num) == (100000, 10000)


@pytest.mark.unit
def test_residue_numbers_below_minus_999_raise_on_write(pdb_dir, tmp_path):
    table = pdb.load_as_dataframe(str(pdb_dir / "1DAW.pdb"))
    table["resseq"] = table["resseq"].replace({7: -1001, 8: -1000})
    with pytest.raises(ValueError, match="SER A -1001, LYS A -1000.*mmCIF"):
        pdb.write(table, str(tmp_path / "low.pdb"))


@pytest.mark.unit
@pytest.mark.parametrize("field", ["3-", "-3"])
def test_charges_are_read_in_either_sign_order(pdb_dir, tmp_path, field):
    path = _write_edited(
        pdb_dir,
        tmp_path,
        lambda line: line[:78] + field if line.startswith(LAST_ATOM) else line,
    )
    assert pdb.load_as_dataframe(path)["charge"].iloc[-1] == -3


@pytest.mark.unit
def test_charges_are_written_digit_first(pdb_dir, tmp_path):
    table = pdb.load_as_dataframe(str(pdb_dir / "1DAW.pdb"))
    table.loc[table.index[-1], "charge"] = -1
    path = str(tmp_path / "charged.pdb")
    pdb.write(table, path)

    with open(path) as f:
        last = [line for line in f if line.startswith(("ATOM", "HETATM"))][-1]
    assert last[78:80] == "1-"
    assert pdb.load_as_dataframe(path)["charge"].iloc[-1] == -1


def _rename_chains(source, tmp_path, names):
    """Copy ``source`` with its one-character chain IDs mapped through ``names``.

    A two-character ID takes columns 21-22 (and 51-52 of a LINK record), as gemmi
    reads and writes it.
    """
    lines = []
    for line in source.read_text().splitlines():
        if line.startswith((*ATOM_RECORDS, "TER", "LINK")) and len(line) > 21:
            line = f"{line[:20]}{names[line[21]]:>2}{line[22:]}"
        if line.startswith("LINK"):
            line = f"{line[:50]}{names[line[51]]:>2}{line[52:]}"
        lines.append(line)
    path = tmp_path / source.name
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.unit
def test_two_character_chains_stay_apart(pdb_dir, tmp_path):
    """AA and BA are two chains in the atoms and the LINK records, as gemmi reads them."""
    source, names = pdb_dir / "3E98.pdb", {"A": "AA", "B": "BA"}
    path = _rename_chains(source, tmp_path, names)
    original, renamed = pdb.read(str(source)), pdb.read(str(path))

    chains = renamed.dataframe["chainid"]
    assert chains.tolist() == original.dataframe["chainid"].map(names).tolist()
    assert set(chains) == {chain.name for chain in gemmi.read_structure(str(path))[0]}
    assert len(renamed.links) > 0
    for column in ("chainid1", "chainid2"):
        expected = original.links[column].map(names)
        assert renamed.links[column].tolist() == expected.tolist()


@pytest.mark.unit
def test_two_character_chains_round_trip(pdb_dir, tmp_path):
    """ATOM, HETATM and ANISOU records are written as read, and a digit-only name is
    not turned into a number."""
    path = _rename_chains(pdb_dir / "7L84.pdb", tmp_path, {"A": "01"})
    table = pdb.load_as_dataframe(str(path))
    assert set(table["chainid"]) == {"01"}
    assert table["anisou_flag"].sum() == 1209

    out = tmp_path / "out.pdb"
    pdb.write(table, str(out))

    def identities(file):
        lines = file.read_text().splitlines()
        return [line[:27] for line in lines if line.startswith(ATOM_RECORDS)]

    assert identities(out) == identities(path)


@pytest.mark.unit
def test_model_keeps_two_character_chains_and_their_bonds(pdb_dir, tmp_path):
    names = {chain: f"{chain}A" for chain in "ABCD"}
    path = _rename_chains(pdb_dir / "3A5V.pdb", tmp_path, names)
    original = Model().load_pdb(str(pdb_dir / "3A5V.pdb"))
    model = Model().load_pdb(str(path))
    assert set(model.ctx.topology.residues.chain.tolist()) == set(names.values())
    assert model.connections() == original.connections()

    model.write_pdb(str(tmp_path / "out.pdb"))
    written = gemmi.read_structure(str(tmp_path / "out.pdb")).connections
    partners = [p.chain_name for c in written for p in (c.partner1, c.partner2)]
    assert {"AA", "BA"} <= set(partners) <= set(names.values())


@pytest.mark.unit
@pytest.mark.parametrize("writer", ["write", "write_multi_model"])
def test_chain_names_beyond_two_characters_raise_on_write(pdb_dir, tmp_path, writer):
    """PDB has no room for them; nothing is written, not even a header."""
    table = pdb.load_as_dataframe(str(pdb_dir / "3E98.pdb"))
    table["chainid"] = table["chainid"].replace({"A": "AAA", "B": "AAB"})
    path = tmp_path / "long.pdb"
    with pytest.raises(ValueError, match="AAA, AAB.*mmCIF"):
        if writer == "write":
            pdb.write(table, str(path))
        else:
            pdb.write_multi_model([table], str(path))
    assert not path.exists()
