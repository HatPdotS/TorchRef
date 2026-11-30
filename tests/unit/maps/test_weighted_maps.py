"""Tests for the sigma_A-weighted map types of torchref.maps.Map."""

import pytest
import torch

from torchref.io import ReflectionData
from torchref.maps import Map
from torchref.model.model_ft import ModelFT
from torchref.refinement.targets.xray import create_xray_target
from torchref.scaling import Scaler


@pytest.fixture(scope="module")
def fitted(sample_structure_pair):
    """1DAW model, a fitted scaler and the ml target's sigma_A estimate."""
    model = ModelFT().load_cif(str(sample_structure_pair["model"]))
    data = ReflectionData().load_mtz(str(sample_structure_pair["reflections"]))
    scaler = Scaler(model, data)
    scaler.initialize()
    scaler.refine_lbfgs()
    target = create_xray_target(data=data, model=model, scaler=scaler, mode="ml")
    with torch.no_grad():
        estimate = target.sigma_a_estimate()
    return model, data, scaler, estimate


def weighted_map(model, data, scaler, estimate, map_type, exclude_free):
    """A weighted map of ``model`` on one fixed grid."""
    return Map(
        data,
        model,
        gridsize=(48, 48, 48),
        map_type=map_type,
        scaler=scaler,
        sigma_a=estimate,
        exclude_free=exclude_free,
    ).calculate()


def test_sigma_a_estimate_is_full_size_and_bounded(fitted):
    """The estimate covers every reflection, with sigma_A in [0, 1] and positive beta."""
    _, data, _, estimate = fitted
    assert estimate.alpha.shape == data.F.shape
    assert ((estimate.sigma_a >= 0) & (estimate.sigma_a <= 1)).all()
    assert (estimate.beta > 0).all()


def test_weighted_maps_differ_by_the_dfc_map(fitted):
    """The 2mFo-DFc map less the mFo-DFc map is the D F_calc map: it matches the F_calc
    map up to D, a smooth function of resolution, so the two correlate closely."""
    model, data, scaler, estimate = fitted
    two_m = weighted_map(model, data, scaler, estimate, "2mFo-DFc", False)
    difference = weighted_map(model, data, scaler, estimate, "mFo-DFc", False)
    fcalc = Map(data, model, gridsize=(48, 48, 48), map_type="Fcalc", scaler=scaler)
    d_fc = (two_m - difference).flatten()
    correlation = torch.corrcoef(torch.stack([d_fc, fcalc.calculate().flatten()]))[0, 1]
    assert correlation > 0.9


def test_excluded_free_reflections_do_not_reach_the_map(sample_structure_pair, fitted):
    """With ``exclude_free``, changing the free amplitudes leaves the map unchanged; the
    map from all reflections does change."""
    model, _, scaler, estimate = fitted
    data = ReflectionData().load_mtz(str(sample_structure_pair["reflections"]))
    before = weighted_map(model, data, scaler, estimate, "mFo-DFc", True)
    before_all = weighted_map(model, data, scaler, estimate, "mFo-DFc", False)
    with torch.no_grad():
        data.F[data.free.mask] *= 1.5
    after = weighted_map(model, data, scaler, estimate, "mFo-DFc", True)
    after_all = weighted_map(model, data, scaler, estimate, "mFo-DFc", False)
    torch.testing.assert_close(after, before)
    assert not torch.allclose(after_all, before_all)
