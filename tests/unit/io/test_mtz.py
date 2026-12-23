"""MTZReader column selection and free-set interpretation, on 1DAW.mtz."""

import numpy as np
import pytest
import reciprocalspaceship as rs

from torchref.io.datasets.reflection_data import ReflectionData
from torchref.io.mtz import MTZReader


def _rewrite(mtz_dir, tmp_path, edit):
    """Write a copy of 1DAW.mtz after ``edit(ds)`` and return its path."""
    ds = rs.read_mtz(str(mtz_dir / "1DAW.mtz"))
    ds = edit(ds)
    path = tmp_path / "edited.mtz"
    ds.write_mtz(str(path))
    return str(path)


def _load(path, column_names=None):
    data = ReflectionData()
    data.load_mtz(path, column_names=column_names)
    return data


@pytest.mark.unit
def test_free_value_is_the_minority_among_valid_rows(mtz_dir, tmp_path):
    """A Phenix column (1 = free) keeps its free set when most rows are excluded.

    Zeros are the work set here although they are fewer than half of all rows:
    the excluded rows do not vote, as in rfree.read_free_set.
    """
    phenix = {}

    def edit(ds):
        flags = np.where(ds["FreeR_flag"].to_numpy() == 0, 1, 0)
        flags[np.arange(len(flags)) % 5 < 3] = -1
        phenix["flags"] = flags
        ds["FreeR_flag"] = rs.DataSeries(flags, index=ds.index).astype("I")
        return ds

    data, _, _ = MTZReader().read(_rewrite(mtz_dir, tmp_path, edit))()
    flags = phenix["flags"]
    expected = np.where(flags < 0, -1, np.where(flags == 1, 0, 1))
    np.testing.assert_array_equal(data["R-free-flags"], expected)


@pytest.mark.unit
def test_free_column_without_a_valid_flag_is_dropped_with_a_warning(mtz_dir, tmp_path, caplog):
    """The dropped column is named in a warning, and load draws a new free set."""

    def edit(ds):
        flags = np.full(len(ds), -1)
        ds["FreeR_flag"] = rs.DataSeries(flags, index=ds.index).astype("I")
        return ds

    data = _load(_rewrite(mtz_dir, tmp_path, edit))
    assert "'FreeR_flag'" in caplog.text
    assert data.rfree_source.startswith("Generated")
    assert bool(data.masks["flagged_initial"].all())


@pytest.mark.unit
def test_amplitude_pin_loads_amplitudes_beside_intensities(mtz_dir):
    """Pinning F turns off the intensity search, so French-Wilson does not run."""
    data = _load(str(mtz_dir / "1DAW.mtz"), {"F": "FP", "SIGF": "SIGFP"})
    assert data.amplitude_source == "FP"
    assert data.intensity_source is None


@pytest.mark.unit
def test_pinned_intensity_column_is_read_as_intensities(mtz_dir, tmp_path):
    """A column pinned under "F" whose MTZ type is J is an intensity pin."""
    path = _rewrite(
        mtz_dir,
        tmp_path,
        lambda ds: ds.rename(columns={"I": "I_light", "SIGI": "SIGI_light"}),
    )
    data = _load(path, {"F": "I_light", "SIGF": "SIGI_light"})
    assert data.intensity_source == "I_light"
    assert data.amplitude_source is None


@pytest.mark.unit
def test_amplitude_pin_wins_over_stacked_intensities(mtz_dir, tmp_path):
    """Stacking's choice of I(+)/I(-) yields to a pinned amplitude column."""
    path = _rewrite(
        mtz_dir,
        tmp_path,
        lambda ds: ds.stack_anomalous().unstack_anomalous(["I", "SIGI"]),
    )
    stacked = _load(path)
    assert not stacked.friedel_merged
    assert stacked.intensity_source == "I"

    pinned = _load(path, {"F": "FP", "SIGF": "SIGFP"})
    assert pinned.amplitude_source == "FP"
    assert pinned.intensity_source is None


def _rename(names):
    return lambda ds: ds[["FP", "SIGFP", "FreeR_flag"]].rename(columns=names)


@pytest.mark.unit
@pytest.mark.parametrize("label", ["FC", "FCALC", "F-model"])
def test_a_calculated_column_is_read_only_when_named(mtz_dir, tmp_path, label):
    """Model amplitudes are never taken for observations; the error lists the file's
    columns and the option that names one. Named, the column loads."""
    path = _rewrite(mtz_dir, tmp_path, _rename({"FP": label}))
    with pytest.raises(ValueError, match="-csf") as error:
        _load(path)
    assert label in str(error.value) and "SIGFP" in str(error.value)

    data = _load(path, {"F": label, "SIGF": "SIGFP"})
    assert data.amplitude_source == label


@pytest.mark.unit
def test_an_unrecognised_observed_label_beside_a_calculated_one(mtz_dir, tmp_path):
    """The measured column is asked for, not replaced by FC."""

    def edit(ds):
        ds["FC"] = ds["FP"].copy()
        return ds[["FP", "SIGFP", "FC"]].rename(
            columns={"FP": "Fobs_native", "SIGFP": "SIGFobs_native"}
        )

    path = _rewrite(mtz_dir, tmp_path, edit)
    with pytest.raises(ValueError, match="Fobs_native"):
        _load(path)
    assert _load(path, {"F": "Fobs_native"}).amplitude_source == "Fobs_native"


@pytest.mark.unit
@pytest.mark.parametrize(
    "pins",
    [
        {"F": "FP", "SIGF": "SIGFPP"},
        {"F": "I", "SIGF": "SIGII"},
        {"I": "I", "SIGI": "SIGII"},
        {"SIGF": "SIGFPP"},
        {"F": "FPP"},
    ],
)
@pytest.mark.parametrize("anomalous", [None, False])
def test_a_named_column_that_is_missing_is_an_error(mtz_dir, pins, anomalous):
    """No sigma is estimated in place of a column the caller asked for."""
    data = ReflectionData()
    with pytest.raises(ValueError, match="not found in MTZ.*Available.*SIGFP"):
        data.load_mtz(str(mtz_dir / "1DAW.mtz"), column_names=pins, anomalous=anomalous)


@pytest.mark.unit
def test_a_sigma_named_without_its_data_column_warns(mtz_dir, caplog):
    """SIGFP alone does not select FP: I is read with its own sigma, and the load says
    that SIGFP is not applied. Naming the sigma in use says nothing."""
    data = _load(str(mtz_dir / "1DAW.mtz"), {"SIGF": "SIGI"})
    assert data.intensity_source == "I" and caplog.text == ""

    _load(str(mtz_dir / "1DAW.mtz"), {"SIGF": "SIGFP"})
    assert "'SIGFP' is not applied to 'I'" in caplog.text


@pytest.mark.unit
def test_averaged_pairs_with_an_unlisted_name_are_read(mtz_dir, tmp_path):
    """A merged read takes the only observed pair in the file whatever it is called."""
    path = _rewrite(
        mtz_dir,
        tmp_path,
        lambda ds: ds[["FP", "SIGFP"]]
        .rename(columns={"FP": "F_xds", "SIGFP": "SIGF_xds"})
        .unstack_anomalous(["F_xds", "SIGF_xds"]),
    )
    data = ReflectionData().load_mtz(path, anomalous=False)
    assert data.friedel_merged is True and data.amplitude_source == "F_xds"
