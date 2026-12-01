"""Tests for the sigma_A-weighted map types of torchref.maps.Map."""

import pytest
import torch

from torchref.io import ReflectionData
from torchref.maps import Map
from torchref.model.model_ft import ModelFT
from torchref.refinement.model_error_estimation.sigma_a import sigma_a_from_data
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


def weighted_map(
    model,
    data,
    scaler,
    estimate,
    map_type,
    exclude_free,
    fill_free=False,
    gridsize=(48, 48, 48),
):
    """A weighted map of ``model`` on one fixed grid."""
    return Map(
        data,
        model,
        gridsize=gridsize,
        map_type=map_type,
        scaler=scaler,
        sigma_a=estimate,
        exclude_free=exclude_free,
        fill_free=fill_free,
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


def test_map_estimates_the_likelihoods_sigma_a(fitted):
    """Without ``sigma_a``, the map is weighted by the estimate the ``ml`` target is
    evaluated with: the standalone estimate equals the target's, and so do the maps."""
    model, data, scaler, estimate = fitted
    with torch.no_grad():
        fcalc = scaler(data.structure_factors(model, cached=False))
    standalone = sigma_a_from_data(data, fcalc.abs())
    torch.testing.assert_close(standalone.alpha, estimate.alpha)
    torch.testing.assert_close(standalone.beta, estimate.beta)
    given = weighted_map(model, data, scaler, estimate, "2mFo-DFc", False)
    estimated = weighted_map(model, data, scaler, None, "2mFo-DFc", False)
    torch.testing.assert_close(estimated, given)


def test_filled_free_reflections_carry_the_model_term(sample_structure_pair, fitted):
    """With ``fill_free``, the 2mFo-DFc map of the work set gains the D F_calc terms of
    the free reflections -- what the D F_calc map (2mFo-DFc less mFo-DFc) of all
    reflections has over that of the work set -- without reading the free amplitudes.
    The mFo-DFc map, whose expected term is zero, does not change."""
    model, _, scaler, estimate = fitted
    data = ReflectionData().load_mtz(str(sample_structure_pair["reflections"]))

    def calculate(map_type, exclude_free, fill_free=False):
        # Maps of different reflection sets only add up on a grid that holds every
        # index of 1DAW (|h| <= 69, |k| <= 28, |l| <= 22) without wrapping.
        return weighted_map(
            model,
            data,
            scaler,
            estimate,
            map_type,
            exclude_free,
            fill_free,
            gridsize=(144, 60, 48),
        )

    left_out = calculate("2mFo-DFc", True)
    filled = calculate("2mFo-DFc", True, True)
    difference = calculate("mFo-DFc", True)
    d_fc_free = (calculate("2mFo-DFc", False) - calculate("mFo-DFc", False)) - (
        left_out - difference
    )
    assert d_fc_free.abs().max() > 1e-2 * filled.abs().max()
    torch.testing.assert_close(
        filled - left_out, d_fc_free, rtol=0, atol=1e-4 * float(filled.abs().max())
    )
    torch.testing.assert_close(calculate("mFo-DFc", True, True), difference)

    with torch.no_grad():
        data.F[data.free.mask] *= 1.5
    torch.testing.assert_close(calculate("2mFo-DFc", True, True), filled)


def test_fill_free_needs_exclude_free(fitted):
    """Filling reflections that were not left out is refused."""
    model, data, scaler, estimate = fitted
    with pytest.raises(ValueError, match="exclude_free"):
        Map(data, model, map_type="2mFo-DFc", scaler=scaler, fill_free=True)
