"""A space group keeps its setting from file to object to file.

``R 3`` names two settings, on hexagonal and on rhombohedral axes, with different
operators, and groups such as ``P 4/n`` have two origin choices. An MTZ names the
rhombohedral setting; PDB and mmCIF files write both as ``R 3`` and let the cell tell
them apart. The second origin choice is in PDB and mmCIF only: gemmi writes neither MTZ
nor CCP4 headers that record it.
"""

import gemmi
import numpy as np
import pytest
import torch

from torchref import Model, ModelFT, ReflectionData
from torchref.io import cif, hkl, mtz, pdb
from torchref.maps import Map
from torchref.symmetry import SpaceGroup

RHOMBOHEDRAL = (60.0, 60.0, 60.0, 80.0, 80.0, 80.0)
HEXAGONAL = (77.135, 77.135, 120.4, 90.0, 90.0, 120.0)
TETRAGONAL = (60.0, 60.0, 80.0, 90.0, 90.0, 90.0)

RHOMBOHEDRAL_GROUPS = [
    ("R 3:R", RHOMBOHEDRAL),
    ("R 3:H", HEXAGONAL),
    ("R 3 2:R", RHOMBOHEDRAL),
    ("R 3 2:H", HEXAGONAL),
]
ORIGIN_CHOICES = [
    ("P 4/n:1", TETRAGONAL),
    ("P 4/n:2", TETRAGONAL),
    ("P 42/n n m:2", TETRAGONAL),
]

#: Written as the files of these groups always were.
ORDINARY = [
    ("P 1", (40.0, 50.0, 60.0, 80.0, 85.0, 95.0)),
    ("P 1 21 1", (40.0, 50.0, 60.0, 90.0, 100.0, 90.0)),
    ("P 1 1 21", (40.0, 50.0, 60.0, 90.0, 90.0, 100.0)),
    ("C 1 2 1", (143.11, 59.2, 45.81, 90.0, 103.56, 90.0)),
    ("P 21 21 21", (40.0, 50.0, 60.0, 90.0, 90.0, 90.0)),
    ("P 65 2 2", (80.0, 80.0, 90.0, 90.0, 90.0, 120.0)),
]

mtz_groups = pytest.mark.parametrize("xhm, cell", RHOMBOHEDRAL_GROUPS + ORDINARY)
every_group = pytest.mark.parametrize(
    "xhm, cell", RHOMBOHEDRAL_GROUPS + ORIGIN_CHOICES + ORDINARY
)


def _write_mtz(path, xhm, cell):
    """An MTZ of the unique reflections to 6 Å, written by gemmi alone."""
    group, unit_cell = gemmi.SpaceGroup(xhm), gemmi.UnitCell(*cell)
    indices = gemmi.make_miller_array(unit_cell, group, 6.0)
    out = gemmi.Mtz(with_base=True)
    out.spacegroup = group
    out.set_cell_for_all(unit_cell)
    out.add_dataset("d")
    out.add_column("FP", "F")
    out.add_column("SIGFP", "Q")
    f = np.linspace(100.0, 200.0, len(indices))
    out.set_data(np.column_stack([indices, f, 0 * f + 2.0]).astype(np.float32))
    out.write_to_file(str(path))
    return len(indices)


def _write_model(path, name, cell):
    """Two water molecules in ``cell``, the space group written as ``name``."""
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(*cell)
    # CRYST1 has 11 columns for the name.
    st.spacegroup_hm = name if len(name) <= 11 else name.replace(" ", "")
    model, chain = gemmi.Model("1"), gemmi.Chain("A")
    for number in (1, 2):
        residue, atom = gemmi.Residue(), gemmi.Atom()
        residue.name, residue.het_flag = "HOH", "H"
        residue.seqid = gemmi.SeqId(number, " ")
        atom.name, atom.element = "O", gemmi.Element("O")
        atom.pos = gemmi.Position(5.0 * number, 4.0, 3.0)
        residue.add_atom(atom)
        chain.add_residue(residue)
    model.add_chain(chain)
    st.add_model(model)
    if path.suffix == ".pdb":
        st.write_pdb(str(path))
    else:
        st.make_mmcif_document().write_file(str(path))
    return str(path)


def _load_model(path):
    model = Model()
    return model.load_pdb(path) if path.endswith(".pdb") else model.load_cif(path)


def _assert_group(spacegroup, xhm):
    assert spacegroup.xhm == xhm
    assert spacegroup.n_ops == len(gemmi.SpaceGroup(xhm).operations())


@pytest.mark.unit
@mtz_groups
def test_mtz_round_trip(tmp_path, xhm, cell):
    """Read, copied, saved to a state dict and written: always the file's own group."""
    n = _write_mtz(tmp_path / "in.mtz", xhm, cell)
    data = ReflectionData().load_mtz(str(tmp_path / "in.mtz"))

    _assert_group(data.spacegroup, xhm)
    # Operators of another setting merge reflections that are not equivalent.
    assert len(torch.unique(data.hkl, dim=0)) == n
    _assert_group(ReflectionData._from_state(data._get_state()).spacegroup, xhm)

    data.write_mtz(str(tmp_path / "out.mtz"))
    assert gemmi.read_mtz_file(str(tmp_path / "out.mtz")).spacegroup.xhm() == xhm


@pytest.mark.unit
@pytest.mark.parametrize("suffix", [".pdb", ".cif"])
@every_group
def test_model_round_trip(tmp_path, xhm, cell, suffix):
    path = _write_model(tmp_path / f"in{suffix}", xhm, cell)
    model = _load_model(path)
    _assert_group(model.spacegroup, xhm)
    _assert_group(model.copy().spacegroup, xhm)
    assert SpaceGroup(model.to_dataframe().attrs["spacegroup"]).xhm == xhm

    for name in ("out.pdb", "out.cif"):
        out = str(tmp_path / name)
        (model.write_pdb if name.endswith(".pdb") else model.write_cif)(out)
        assert gemmi.read_structure(out).find_spacegroup().xhm() == xhm
        _assert_group(_load_model(out).spacegroup, xhm)


@pytest.mark.unit
@pytest.mark.parametrize("suffix", [".pdb", ".cif"])
@pytest.mark.parametrize("bare", ["R 3", "R 3 2", "R32"])
def test_a_bare_rhombohedral_name_is_settled_by_the_cell(tmp_path, bare, suffix):
    group = gemmi.SpaceGroup(bare).hm
    for cell, setting in ((RHOMBOHEDRAL, "R"), (HEXAGONAL, "H")):
        path = _write_model(tmp_path / f"in{suffix}", bare, cell)
        _assert_group(_load_model(path).spacegroup, f"{group}:{setting}")


@pytest.mark.unit
@pytest.mark.parametrize(
    "xhm, cell, written",
    [
        ("R 3:R", RHOMBOHEDRAL, "R 3"),
        ("R 3 2:H", HEXAGONAL, "R 3 2"),
        ("P 4/n:1", TETRAGONAL, "P 4/n"),
        ("P 4/n:2", TETRAGONAL, "P 4/n:2"),
        ("P 42/n n m:2", TETRAGONAL, "P42/nnm:2"),
        ("P 1 21 1", (40.0, 50.0, 60.0, 90.0, 100.0, 90.0), "P 1 21 1"),
    ],
)
def test_cryst1_names_the_setting_only_where_the_cell_does_not(xhm, cell, written):
    """The name stays inside columns 56-66, so Z keeps columns 67-70."""
    record = pdb._cryst1_record({"cell": cell, "spacegroup": xhm, "z": 4})
    assert record[55:66].strip() == written
    assert record[66:70] == "   4"


@pytest.mark.unit
@mtz_groups
def test_map_header_names_the_setting(tmp_path, xhm, cell):
    path = _write_model(tmp_path / "in.cif", xhm, cell)
    model = ModelFT(max_res=6.0).load_cif(path)
    _write_mtz(tmp_path / "in.mtz", xhm, cell)
    data = ReflectionData().load_mtz(str(tmp_path / "in.mtz"))
    fmap = Map(data, model, map_type="Fcalc")
    fmap.write(str(tmp_path / "out.ccp4"))
    written = gemmi.read_ccp4_map(str(tmp_path / "out.ccp4")).grid.spacegroup
    assert written.xhm() == xhm


@pytest.mark.unit
def test_mtz_write_accepts_every_form_of_the_group(tmp_path):
    _write_mtz(tmp_path / "in.mtz", "R 3:R", RHOMBOHEDRAL)
    reader = mtz.read(str(tmp_path / "in.mtz"))
    _, cell, name = reader()
    df = reader.mtz_data.reset_index()
    for group in (name, SpaceGroup(name), gemmi.SpaceGroup(name)):
        out = str(tmp_path / "out.mtz")
        mtz.write(df, cell, group, out)
        assert gemmi.read_mtz_file(out).spacegroup.xhm() == "R 3:R"


@pytest.mark.unit
@pytest.mark.parametrize(
    "group", ["R 3", "R 3:R", SpaceGroup("R 3:R"), gemmi.SpaceGroup("R 3:R")], ids=str
)
def test_crystfel_reader_keeps_the_setting(tmp_path, group):
    path = tmp_path / "in.hkl"
    path.write_text(
        "CrystFEL reflection list version 2.0\nSymmetry: 3_R\n"
        "   h    k    l          I    phase   sigma(I)   nmeas\n"
        "   1    2    3     100.00        -      10.00       5\n"
        "End of reflections\n"
    )
    _, _, name = hkl.read(str(path), RHOMBOHEDRAL, group)()
    assert SpaceGroup(name).xhm == "R 3:R"


@pytest.mark.unit
def test_reflection_cif_uses_the_cell(tmp_path):
    path = tmp_path / "in.cif"
    lines = [
        "data_r",
        *(
            f"_cell.{tag} {value}"
            for tag, value in zip(
                ("length_a", "length_b", "length_c")
                + ("angle_alpha", "angle_beta", "angle_gamma"),
                RHOMBOHEDRAL,
            )
        ),
        "_symmetry.space_group_name_H-M 'R 3 2'",
        "loop_",
        "_refln.index_h",
        "_refln.index_k",
        "_refln.index_l",
        "_refln.F_meas_au",
        "_refln.F_meas_sigma_au",
        "1 2 3 100.0 2.0",
        "2 3 1 110.0 2.0",
        "",
    ]
    path.write_text("\n".join(lines))
    assert cif.ReflectionCIFReader(str(path)).spacegroup == "R 3 2:R"
