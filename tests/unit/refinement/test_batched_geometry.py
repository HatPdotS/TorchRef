"""Unit tests for vectorized batched_geometry_nll."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from torchref.config import get_float_dtype
from torchref.model import Model
from torchref.refinement.targets.geometry import (
    AngleTarget,
    BondTarget,
    ChiralTarget,
    PlanarityTarget,
    TorsionTarget,
    batched_geometry_nll,
)

_FILES = Path(__file__).resolve().parents[2] / "files"


def _devices():
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available() and get_float_dtype() != torch.float64:
        devs.append(torch.device("mps"))
    return devs


@pytest.mark.unit
@pytest.mark.parametrize("device", _devices())
def test_batched_geometry_nll_matches_individual_targets_and_gradients_1daw(device):
    """batched_geometry_nll matches per-member geometry targets in value and gradient on 1DAW."""
    model = Model(device=device).load_pdb(str(_FILES / "pdb" / "1DAW.pdb"))
    restraints = model.restraints
    xyz0 = model.xyz().detach()

    # Build a 4-member perturbed conformer batch
    batch = 4
    gen = torch.Generator(device="cpu").manual_seed(17)
    noise = torch.randn((batch, *xyz0.shape), generator=gen, dtype=xyz0.dtype) * 0.15
    xyz_batch = (xyz0.unsqueeze(0) + noise.to(device)).detach().requires_grad_(True)

    # Evaluate via batched_geometry_nll
    comps = batched_geometry_nll(restraints, xyz_batch, return_components=True)
    total_batched = comps["total"]
    total_batched.backward()
    grad_batched = xyz_batch.grad.detach().clone()

    # Evaluate via TorchRef's individual single-model targets per member
    ref_totals = {k: 0.0 for k in ("bond", "angle", "chiral", "torsion_all", "planarity")}
    ref_grads = []
    for b in range(batch):
        m = model.copy()
        with torch.no_grad():
            m.xyz.refinable_params.copy_(xyz_batch[b].detach())
            m.xyz.reset_forward_cache()
        m.xyz.refinable_params.grad = None
        bond_l = BondTarget(m)()
        angle_l = AngleTarget(m)()
        chiral_l = ChiralTarget(m)()
        torsion_l = TorsionTarget(m)()
        plane_l = PlanarityTarget(m)()
        member_total = bond_l + angle_l + chiral_l + torsion_l + plane_l
        member_total.backward()

        ref_totals["bond"] += float(bond_l.detach())
        ref_totals["angle"] += float(angle_l.detach())
        ref_totals["chiral"] += float(chiral_l.detach())
        ref_totals["torsion_all"] += float(torsion_l.detach())
        ref_totals["planarity"] += float(plane_l.detach())
        ref_grads.append(m.xyz.refinable_params.grad.detach().clone())

    ref_grad_batch = torch.stack(ref_grads, dim=0)
    ref_grand_total = sum(ref_totals.values())

    assert float(comps["bond"].detach()) == pytest.approx(ref_totals["bond"], rel=1e-4, abs=1e-3)
    assert float(comps["angle"].detach()) == pytest.approx(ref_totals["angle"], rel=1e-4, abs=1e-3)
    assert float(comps["chiral"].detach()) == pytest.approx(ref_totals["chiral"], rel=1e-4, abs=1e-3)
    assert float((comps["torsion"] + comps["omega"]).detach()) == pytest.approx(
        ref_totals["torsion_all"], rel=1e-4, abs=1e-3
    )
    assert float(comps["planarity"].detach()) == pytest.approx(
        ref_totals["planarity"], rel=1e-4, abs=1e-3
    )
    assert float(total_batched.detach()) == pytest.approx(ref_grand_total, rel=1e-4, abs=1e-2)
    assert torch.allclose(grad_batched, ref_grad_batch, rtol=1e-3, atol=1e-2)


@pytest.mark.unit
def test_batched_geometry_nll_single_structure_and_ablation_flags():
    """2-D (n_atoms, 3) input and include_torsions/include_omega flags work cleanly."""
    device = torch.device("cpu")
    model = Model(device=device).load_pdb(str(_FILES / "pdb" / "1DAW.pdb"))
    xyz = model.xyz().detach()

    full_2d = batched_geometry_nll(model.restraints, xyz)
    full_3d = batched_geometry_nll(model.restraints, xyz.unsqueeze(0))
    assert torch.allclose(full_2d, full_3d, rtol=1e-6, atol=1e-5)

    no_tors = batched_geometry_nll(
        model.restraints, xyz, include_torsions=False, include_omega=False, return_components=True
    )
    assert float(no_tors["torsion"]) == 0.0
    assert float(no_tors["omega"]) == 0.0
    assert float(no_tors["bond"]) != 0.0
