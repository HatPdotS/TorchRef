"""``batched_geometry_nll`` against the geometry targets, conformer by conformer."""

import inspect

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


def _batch(model, size, sigma=0.1):
    """``size`` conformers around the model, displaced by ``sigma`` Å per axis."""
    xyz = model.xyz().detach()
    generator = torch.Generator().manual_seed(17)
    noise = torch.randn((size, *xyz.shape), generator=generator, dtype=xyz.dtype)
    return xyz + sigma * noise.to(xyz.device)


def _reference(model, conformer, **torsion_options):
    """The targets' losses and summed gradient at one conformer."""
    model = model.copy()
    with torch.no_grad():
        model.xyz.refinable_params.copy_(conformer)
    assert torch.equal(model.xyz().detach(), conformer)
    losses = {
        "bond": BondTarget(model)(),
        "angle": AngleTarget(model)(),
        "chiral": ChiralTarget(model)(),
        "torsion+omega": TorsionTarget(model, **torsion_options)(),
        "planarity": PlanarityTarget(model)(),
    }
    sum(losses.values()).backward()
    values = {key: loss.item() for key, loss in losses.items()}
    return values, model.xyz.refinable_params.grad


@pytest.mark.unit
@pytest.mark.parametrize(
    "code, device",
    [
        ("1DAW", "cpu"),
        pytest.param("1DAW", "mps", marks=[pytest.mark.gpu, pytest.mark.mps]),
        pytest.param("1DAW", "cuda", marks=[pytest.mark.gpu, pytest.mark.cuda]),
        # Alternates and disulfides.
        ("3A5V", "cpu"),
        ("7L84", "cpu"),
    ],
)
def test_matches_the_targets_in_value_and_gradient(pdb_dir, code, device):
    if device == "mps" and get_float_dtype() == torch.float64:
        pytest.skip("MPS has no float64")
    model = Model(device=torch.device(device)).load_pdb(str(pdb_dir / f"{code}.pdb"))
    if code != "1DAW":
        assert len(model.restraints.restraints["torsion"]["disulfide"]["indices"])
    xyz = _batch(model, 3).requires_grad_()

    terms = batched_geometry_nll(model.restraints, xyz, return_components=True)
    terms["total"].backward()

    references = [_reference(model, conformer) for conformer in xyz.detach()]
    expected = {
        key: sum(values[key] for values, _ in references) for key in references[0][0]
    }
    actual = {key: term.item() for key, term in terms.items()}
    actual["torsion+omega"] = actual.pop("torsion") + actual.pop("omega")
    assert actual.pop("total") == pytest.approx(sum(expected.values()), rel=1e-5)
    assert actual == pytest.approx(expected, rel=1e-5)
    for grad, (_, reference) in zip(xyz.grad, references):
        assert (grad - reference).norm() <= 1e-5 * reference.norm()


@pytest.mark.unit
def test_cis_weights_default_to_the_targets_and_reach_the_loss(pdb_dir):
    mine = inspect.signature(batched_geometry_nll).parameters
    target = inspect.signature(TorsionTarget).parameters
    weights = {"w_cis_proline": 0.4, "w_cis_general": 0.1}
    for name in weights:
        assert mine[name].default == target[name].default

    model = Model(device=torch.device("cpu")).load_pdb(str(pdb_dir / "1DAW.pdb"))
    xyz = _batch(model, 1)
    terms = batched_geometry_nll(
        model.restraints, xyz, return_components=True, **weights
    )
    expected, _ = _reference(model, xyz[0], **weights)
    assert (terms["torsion"] + terms["omega"]).item() == pytest.approx(
        expected["torsion+omega"], rel=1e-5
    )


@pytest.mark.unit
def test_input_shapes_and_switched_off_terms(pdb_dir):
    model = Model(device=torch.device("cpu")).load_pdb(str(pdb_dir / "1DAW.pdb"))
    restraints, xyz = model.restraints, model.xyz().detach()

    assert torch.equal(
        batched_geometry_nll(restraints, xyz),
        batched_geometry_nll(restraints, xyz[None]),
    )

    full = batched_geometry_nll(restraints, xyz, return_components=True)
    part = batched_geometry_nll(
        restraints,
        xyz,
        include_torsions=False,
        include_omega=False,
        return_components=True,
    )
    assert part["torsion"] == 0 and part["omega"] == 0
    assert part["bond"] == full["bond"] != 0

    with pytest.raises(ValueError, match="shape"):
        batched_geometry_nll(restraints, xyz.flatten())
    # One atom short, a tiled index would land on the next conformer.
    with pytest.raises(ValueError, match="atoms per conformer"):
        batched_geometry_nll(restraints, xyz[None, :-1].repeat(2, 1, 1))
