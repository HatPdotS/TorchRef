"""The reflection loader the command-line tools share."""

import pytest
import reciprocalspaceship as rs
import torch

from torchref.cli._common import load_reflection_data

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("suffix", ["mtz", "cif"])
def test_load_reflection_data_is_friedel_merged(mtz_dir, cif_sf_dir, tmp_path, suffix):
    """F(+)/F(-) and I(+)/I(-) are averaged, one row per unique reflection."""
    if suffix == "mtz":
        path = tmp_path / "pairs.mtz"
        ds = rs.read_mtz(str(mtz_dir / "1DAW.mtz"))
        ds.unstack_anomalous(columns=["FP", "SIGFP", "I", "SIGI"]).write_mtz(str(path))
    else:
        path = cif_sf_dir / "7L84-sf.cif"

    data = load_reflection_data(str(path), device="cpu")

    assert data.friedel_merged is True
    assert len(torch.unique(data.hkl, dim=0)) == len(data.hkl)
