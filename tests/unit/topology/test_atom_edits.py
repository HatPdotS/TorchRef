"""Tests for adding and removing atoms on a node-only Topology."""

import numpy as np
import pytest

from torchref.topology import Topology


@pytest.fixture
def dipeptide():
    """Two residues of chain A, three atoms each."""
    return Topology.from_columns(
        {
            "name": np.array(["N", "CA", "C", "N", "CA", "C"]),
            "element": np.array(["N", "C", "C", "N", "C", "C"]),
            "altloc": np.full(6, " "),
            "chain": np.full(6, "A"),
            "resseq": np.array([1, 1, 1, 2, 2, 2]),
            "icode": np.full(6, ""),
            "resname": np.array(["ALA"] * 3 + ["GLY"] * 3),
            "is_hetatm": np.zeros(6, dtype=bool),
            "charge": np.zeros(6, dtype=np.int64),
        }
    )


def test_new_residues_follow_the_existing_atoms(dipeptide):
    """Atoms of residues the topology does not have go at the end in the order given,
    each run of one ``(chain, resseq)`` a residue, with the optional columns filled
    in; the topology they were added to is unchanged."""
    waters = {
        "name": ["O", "O"],
        "element": ["O", "O"],
        "chain": ["W", "W"],
        "resseq": [1, 2],
        "resname": ["HOH", "HOH"],
        "is_hetatm": [True, True],
    }
    grown, order = dipeptide.with_atoms(waters)
    assert order.tolist() == list(range(8))
    assert grown.n_atoms == 8 and grown.n_residues == 4
    columns = grown.columns()
    assert columns["resname"].tolist()[6:] == ["HOH", "HOH"]
    assert columns["altloc"].tolist()[6:] == [" ", " "]
    assert columns["is_hetatm"].tolist() == [False] * 6 + [True, True]
    assert grown.is_water.tolist() == [False] * 6 + [True, True]
    assert dipeptide.n_atoms == 6 and not grown.connected


def test_an_atom_of_an_existing_residue_joins_it(dipeptide):
    """An atom naming residue 1 lands directly after that residue's atoms instead of
    splitting it, and ``order`` says where every row came from."""
    oxygen = {
        "name": ["O"],
        "element": ["O"],
        "chain": ["A"],
        "resseq": [1],
        "resname": ["ALA"],
    }
    grown, order = dipeptide.with_atoms(oxygen)
    assert order.tolist() == [0, 1, 2, 6, 3, 4, 5]
    assert grown.n_residues == 2
    assert grown.columns()["name"].tolist() == ["N", "CA", "C", "O", "N", "CA", "C"]


def test_with_atoms_rejects_incomplete_identity(dipeptide):
    """A missing required column, an unknown one and ragged columns are refused."""
    with pytest.raises(ValueError, match="resname"):
        dipeptide.with_atoms(
            {"name": ["O"], "element": ["O"], "chain": ["W"], "resseq": [1]}
        )
    complete = {
        "name": ["O"],
        "element": ["O"],
        "chain": ["W"],
        "resseq": [1],
        "resname": ["HOH"],
    }
    with pytest.raises(ValueError, match="Unknown"):
        dipeptide.with_atoms({**complete, "tempfactor": [20.0]})
    with pytest.raises(ValueError, match="length"):
        dipeptide.with_atoms({**complete, "resseq": [1, 2]})


@pytest.mark.parametrize(
    "remove", [[False, True, False, True, True, True], [1, 3, 4, 5]]
)
def test_without_atoms_takes_a_mask_or_rows(dipeptide, remove):
    """Dropping one atom of the first residue and all of the second leaves two atoms
    in one residue, and ``kept`` names the rows they were."""
    shrunk, kept = dipeptide.without_atoms(np.asarray(remove))
    assert kept.tolist() == [0, 2]
    assert shrunk.n_residues == 1
    assert shrunk.columns()["name"].tolist() == ["N", "C"]
    assert dipeptide.n_atoms == 6
