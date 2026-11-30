"""Water picking on a deposited structure: ModelFT.solvate and pick_waters on 1DAW."""

import numpy as np
import pytest
import torch

from torchref.io import ReflectionData
from torchref.maps import WaterPickingRules, pick_waters
from torchref.maps.peaks import nearest_images
from torchref.model.model_ft import ModelFT


@pytest.fixture(scope="module")
def stripped(sample_structure_pair):
    """1DAW without its waters, the deposited water sites and the data."""
    model = ModelFT().load_cif(str(sample_structure_pair["model"]))
    data = ReflectionData().load_mtz(str(sample_structure_pair["reflections"]))
    is_water = torch.as_tensor(np.asarray(model.ctx.topology.atoms.resname) == "HOH")
    deposited = model.xyz().detach()[is_water]
    return model.select("not resname HOH"), deposited, data


@pytest.fixture(scope="module")
def solvated(stripped):
    """The stripped model after ``solvate``."""
    protein, _, data = stripped
    return protein.solvate(data)


@pytest.mark.integration
def test_solvate_adds_waters_and_leaves_the_model(stripped, solvated):
    """The new atoms are single-oxygen HOH in a chain of their own, appended after the
    original atoms, which keep their positions; the original model is unchanged."""
    protein, _, _ = stripped
    n = len(protein.xyz())
    assert len(solvated.xyz()) > n
    table = solvated.to_dataframe()
    new = table.iloc[n:]
    assert (new["resname"] == "HOH").all() and (new["element"] == "O").all()
    assert new["chainid"].nunique() == 1
    assert new["chainid"].iloc[0] not in set(table["chainid"].iloc[:n])
    torch.testing.assert_close(solvated.xyz()[:n].detach(), protein.xyz().detach())
    assert len(protein.xyz()) == n


@pytest.mark.integration
def test_solvate_rediscovers_deposited_waters(stripped, solvated):
    """Nearly every picked water sits within 1 Å of a deposited one, and a large part
    of the deposited waters are found again (1DAW at 2.05 Å: 95 % and 46 %)."""
    protein, deposited, data = stripped
    new = solvated.xyz().detach()[len(protein.xyz()) :]
    at_deposited = nearest_images(new, deposited, data.cell, data.spacegroup, 1.0)
    recovered = nearest_images(deposited, new, data.cell, data.spacegroup, 1.0)
    assert np.isfinite(at_deposited.distance).mean() > 0.85
    assert np.isfinite(recovered.distance).mean() > 0.35


@pytest.mark.integration
def test_higher_cutoff_picks_fewer_waters(stripped):
    """A higher peak cutoff picks fewer waters, all above it, and no stage adds sites."""
    protein, _, data = stripped
    default = pick_waters(protein, data)
    strict = pick_waters(protein, data, rules=WaterPickingRules(cutoff=4.0))
    assert len(strict.xyz) < len(default.xyz)
    counts = list(strict.counts.values())
    assert counts == sorted(counts, reverse=True)
    assert (strict.height >= 4.0).all()


def test_rules_reject_an_unknown_hbond_rule():
    """Only the two documented hydrogen-bond rules are accepted."""
    with pytest.raises(ValueError, match="hbond_rule"):
        WaterPickingRules(hbond_rule="closest")
