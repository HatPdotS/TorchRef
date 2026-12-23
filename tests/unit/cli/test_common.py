"""Shared argument helpers of the torchref command-line tools."""

import argparse
import json

import gemmi
import pytest

from torchref import Model
from torchref.cli._common import (
    add_dual_model_args,
    parse_weights,
    write_model_files,
)
from torchref.io import pdb

pytestmark = pytest.mark.unit

_DUAL_INPUTS = ["-dm", "d.pdb", "-lm", "l.pdb", "-dsf", "d.mtz", "-lsf", "l.mtz"]


def test_parse_weights_long_inline_json(tmp_path):
    """An inline dict longer than a file name parses; a JSON file path still does."""
    # No "/": the whole string is then a single path component, too long for one.
    user = {f"similarity_{i:03d}": 1.0 for i in range(20)}
    inline = json.dumps(user)
    assert len(inline) > 255
    assert parse_weights(inline) == (user, None)

    path = tmp_path / "weights.json"
    path.write_text(json.dumps({"xray": 2.0}))
    assert parse_weights(str(path)) == ({"xray": 2.0}, None)


def test_parse_weights_reports_unreadable_input(tmp_path):
    weights, err = parse_weights(str(tmp_path / "absent.json"))
    assert weights == {}
    assert "--weights" in err


@pytest.mark.parametrize("value", ["1.5", "0", "-0.2"])
def test_fraction_range_refuses(value):
    parser = argparse.ArgumentParser()
    add_dual_model_args(parser, fraction_required=False)
    with pytest.raises(SystemExit):
        parser.parse_args([*_DUAL_INPUTS, "--fraction", value])


@pytest.mark.parametrize("value", [0.37, 1.0])
def test_fraction_range_accepts(value):
    parser = argparse.ArgumentParser()
    add_dual_model_args(parser, fraction_required=False)
    args = parser.parse_args([*_DUAL_INPUTS, "--fraction", str(value)])
    assert args.fraction == value


@pytest.mark.parametrize("output_format", ["pdb", "both"])
def test_a_model_the_pdb_format_cannot_hold_is_written_as_mmcif(
    pdb_dir, tmp_path, caplog, output_format
):
    """A finished refinement is never lost to the PDB format's column limits."""
    table = pdb.load_as_dataframe(str(pdb_dir / "3GR5.pdb"))
    table["chainid"] = "AAA"
    model = Model().load(
        lambda: (table, table.attrs["cell"], table.attrs["spacegroup"])
    )

    written = write_model_files(model, tmp_path / "refined", output_format)

    assert written == {"pdb": None, "cif": tmp_path / "refined.cif"}
    assert not (tmp_path / "refined.pdb").exists()
    assert gemmi.read_structure(str(written["cif"]))[0][0].name == "AAA"
    assert "refined.pdb" in caplog.text and "AAA" in caplog.text
