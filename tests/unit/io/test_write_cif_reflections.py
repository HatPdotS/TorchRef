"""Tests for SF-mmCIF reflection writing (``cif.write_reflections`` / ``ReflectionData.write_cif``)."""

import gemmi
import numpy as np
import pytest
import reciprocalspaceship as rs
import torch

from torchref.io import cif
from torchref.io.datasets.reflection_data import ReflectionData
from torchref.model.model_ft import ModelFT

CUT = 3.0
MODEL_CIF_TAGS = [
    "pdbx_F_calc_with_solvent",
    "pdbx_phase_calc_with_solvent",
    "pdbx_FWT",
    "pdbx_PHWT",
    "pdbx_DELFWT",
    "pdbx_DELPHWT",
]


def _fcalc(data, pdb_dir, max_res=2.0, wavelength=None, apply_bijvoet=False):
    model = ModelFT(
        max_res=max_res, wavelength=wavelength, apply_bijvoet=apply_bijvoet
    )
    model.load_pdb(str(pdb_dir / "1DAW.pdb"))
    with torch.no_grad():
        return data.structure_factors(model, cached=False), model


def _load_cif(path):
    data = ReflectionData()
    data.load_cif(str(path))
    return data


def _cif_to_rs(path):
    doc = gemmi.cif.read(str(path))
    rblocks = gemmi.as_refln_blocks(doc)
    assert len(rblocks) == 1
    mtz_obj = gemmi.CifToMtz().convert_block_to_mtz(rblocks[0])
    return rs.io.from_gemmi(mtz_obj), rblocks[0]


@pytest.fixture
def merged_data(mtz_dir):
    data = ReflectionData()
    data.load_mtz(str(mtz_dir / "1DAW.mtz"))
    return data


@pytest.fixture
def cut_data(mtz_dir):
    data = ReflectionData()
    data.load_mtz(str(mtz_dir / "1DAW.mtz"))
    assert data.resolution.min().item() < CUT - 0.5
    data.filter_by_resolution(d_min=CUT)
    return data


@pytest.fixture
def anomalous_data(mtz_dir, tmp_path):
    stacked = tmp_path / "anom_in.mtz"
    rs.read_mtz(str(mtz_dir / "1DAW.mtz")).stack_anomalous().write_mtz(str(stacked))
    data = ReflectionData()
    data.load_mtz(str(stacked))
    return data


@pytest.fixture
def excluded_mtz(mtz_dir, tmp_path):
    """1DAW.mtz with FreeR_flag -1 (excluded) on 500 rows."""
    ds = rs.read_mtz(str(mtz_dir / "1DAW.mtz"))
    flags = ds["FreeR_flag"].to_numpy().copy()
    flags[np.random.default_rng(0).choice(len(ds), 500, replace=False)] = -1
    ds["FreeR_flag"] = rs.DataSeries(flags, index=ds.index).astype("I")
    path = tmp_path / "excluded.mtz"
    ds.write_mtz(str(path))
    return path


class TestMergedSFCIFWrite:
    def test_observation_only_roundtrip(self, merged_data, tmp_path):
        out = tmp_path / "obs-sf.cif"
        merged_data.write_cif(str(out), anomalous=False)

        ds_cif, rblock = _cif_to_rs(out)
        tags = set(rblock.column_labels())
        assert {
            "index_h",
            "index_k",
            "index_l",
            "status",
            "intensity_meas",
            "intensity_sigma",
            "F_meas_au",
            "F_meas_sigma_au",
        } <= tags
        for absent in MODEL_CIF_TAGS:
            assert absent not in tags
        assert len(ds_cif) == len(merged_data.hkl)

        reloaded = _load_cif(out)
        assert torch.equal(reloaded.hkl, merged_data.hkl)
        torch.testing.assert_close(reloaded.cell.data, merged_data.cell.data)
        assert reloaded.spacegroup.number == merged_data.spacegroup.number
        torch.testing.assert_close(reloaded.F, merged_data.F, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            reloaded.F_sigma, merged_data.F_sigma, rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(reloaded.I, merged_data.I, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            reloaded.I_sigma, merged_data.I_sigma, rtol=1e-5, atol=1e-5
        )
        assert torch.equal(reloaded.rfree_flags, merged_data.rfree_flags)
        assert torch.equal(reloaded.masks(), merged_data.masks())

    def test_with_fcalc_matches_mtz_and_respects_masks(
        self, cut_data, pdb_dir, tmp_path
    ):
        fcalc, model = _fcalc(cut_data, pdb_dir, max_res=CUT)
        out_cif = tmp_path / "cut-sf.cif"
        out_mtz = tmp_path / "cut.mtz"
        cut_data.write_cif(str(out_cif), fcalc=fcalc, anomalous=False)
        cut_data.write_mtz(str(out_mtz), fcalc=fcalc, anomalous=False)

        ds_cif, rblock = _cif_to_rs(out_cif)
        ds_mtz = rs.read_mtz(str(out_mtz))
        tags = set(rblock.column_labels())
        assert set(MODEL_CIF_TAGS) <= tags

        mask = cut_data.masks().cpu().numpy()
        assert (~mask).sum() > 1000
        assert len(ds_cif) == len(ds_mtz) == len(mask)

        # Observed columns remain complete; model/map columns are missing outside mask.
        assert np.isfinite(ds_cif["FP"].to_numpy("float32")).all()
        assert np.isfinite(ds_cif["IMEAN"].to_numpy("float32")).all()
        col_pairs = [
            ("FP", "F-obs"),
            ("SIGFP", "SIGF-obs"),
            ("IMEAN", "I-obs"),
            ("SIGIMEAN", "SIGI-obs"),
            ("F-model", "F-model"),
            ("PHIF-model", "PH-model"),
            ("FWT", "FWT"),
            ("PHWT", "PHWT"),
            ("DELFWT", "DELFWT"),
            ("PHDELWT", "PHDELWT"),
        ]
        for cif_col, mtz_col in col_pairs:
            v_cif = ds_cif[cif_col].to_numpy("float32")
            v_mtz = ds_mtz[mtz_col].to_numpy("float32")
            finite_cif = np.isfinite(v_cif)
            finite_mtz = np.isfinite(v_mtz)
            np.testing.assert_array_equal(finite_cif, finite_mtz, err_msg=cif_col)
            if mtz_col in ("F-model", "PH-model", "FWT", "PHWT", "DELFWT", "PHDELWT"):
                np.testing.assert_array_equal(finite_cif, mask, err_msg=cif_col)
            atol = 2e-3 if cif_col.startswith("PH") else 1e-4
            np.testing.assert_allclose(
                v_cif[finite_cif], v_mtz[finite_mtz], rtol=1e-4, atol=atol
            )

        # model_ft fallback produces matching structure factors and maps.
        out_via_model = tmp_path / "cut_model-sf.cif"
        cut_data.write_cif(str(out_via_model), model_ft=model, anomalous=False)
        ds_model, _ = _cif_to_rs(out_via_model)
        assert list(ds_model.columns) == list(ds_cif.columns)
        for col in ("F-model", "PHIF-model", "FWT", "PHWT", "DELFWT", "PHDELWT"):
            a = ds_model[col].to_numpy("float32")
            b = ds_cif[col].to_numpy("float32")
            np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b), err_msg=col)
            fin = np.isfinite(a)
            if col.startswith("PH"):
                diff = (a[fin] - b[fin] + 180.0) % 360.0 - 180.0
                np.testing.assert_allclose(diff, 0.0, atol=5e-2, err_msg=col)
            else:
                np.testing.assert_allclose(a[fin], b[fin], rtol=1e-4, atol=1e-3, err_msg=col)

    def test_without_rfree_flags(self, merged_data, tmp_path):
        merged_data.rfree_flags = None
        out = tmp_path / "no_rfree-sf.cif"
        cif.write_reflections(merged_data, str(out), anomalous=False)
        _, rblock = _cif_to_rs(out)
        assert "status" not in rblock.column_labels()
        reloaded = _load_cif(out)
        assert len(reloaded.hkl) == len(merged_data.hkl)

    def test_mismatched_fcalc_raises(self, merged_data, tmp_path):
        bad = torch.zeros(5, dtype=torch.complex64, device=merged_data.device)
        with pytest.raises(ValueError, match="row-aligned"):
            merged_data.write_cif(str(tmp_path / "bad-sf.cif"), fcalc=bad)


class TestAnomalousSFCIFWrite:
    def test_anomalous_default_and_roundtrip(self, anomalous_data, pdb_dir, tmp_path):
        fcalc, _ = _fcalc(
            anomalous_data, pdb_dir, max_res=2.0, wavelength=1.54, apply_bijvoet=True
        )
        out = tmp_path / "anom-sf.cif"
        # anomalous=None picks anomalous automatically when friedel_merged is False.
        anomalous_data.write_cif(str(out), fcalc=fcalc)

        ds_cif, rblock = _cif_to_rs(out)
        tags = set(rblock.column_labels())
        assert {
            "pdbx_F_plus",
            "pdbx_F_plus_sigma",
            "pdbx_F_minus",
            "pdbx_F_minus_sigma",
            "pdbx_I_plus",
            "pdbx_I_plus_sigma",
            "pdbx_I_minus",
            "pdbx_I_minus_sigma",
            *MODEL_CIF_TAGS,
        } <= tags
        assert "F_meas_au" not in tags
        assert not ds_cif.index.duplicated().any()

        reloaded = _load_cif(out)
        assert reloaded.friedel_merged is False
        assert torch.equal(reloaded.hkl_anomalous, anomalous_data.hkl_anomalous)
        torch.testing.assert_close(
            reloaded.F, anomalous_data.F, rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            reloaded.I, anomalous_data.I, rtol=1e-5, atol=1e-5
        )
        assert torch.equal(reloaded.rfree_flags, anomalous_data.rfree_flags)

    def test_anomalous_observation_only(self, anomalous_data, tmp_path):
        out = tmp_path / "anom_obs-sf.cif"
        anomalous_data.write_cif(str(out), anomalous=True)
        _, rblock = _cif_to_rs(out)
        tags = set(rblock.column_labels())
        assert {"pdbx_F_plus", "pdbx_F_minus", "pdbx_I_plus", "pdbx_I_minus"} <= tags
        for absent in MODEL_CIF_TAGS:
            assert absent not in tags


class TestExcludedFlagsSFCIF:
    @pytest.mark.parametrize("anomalous", [False, True])
    def test_excluded_rows_written_as_x_and_survive_roundtrip(
        self, excluded_mtz, tmp_path, anomalous
    ):
        source = excluded_mtz
        if anomalous:
            source = tmp_path / "excluded_anom.mtz"
            rs.read_mtz(str(excluded_mtz)).stack_anomalous().write_mtz(str(source))
        data = ReflectionData()
        data.load_mtz(str(source))
        n_excluded = int((~data.masks["flagged_initial"]).sum())
        assert n_excluded >= 500

        out = tmp_path / "excluded-sf.cif"
        data.write_cif(str(out), anomalous=anomalous)

        doc = gemmi.cif.read(str(out))
        statuses = list(doc.sole_block().find_values("_refln.status"))
        assert "x" in statuses
        assert "f" in statuses
        assert "o" in statuses

        reloaded = _load_cif(out)
        assert int((~reloaded.masks["flagged_initial"]).sum()) == n_excluded
        assert reloaded.free.n == data.free.n
        assert torch.equal(reloaded.hkl_anomalous, data.hkl_anomalous)
        assert torch.equal(reloaded.masks(), data.masks())


def test_refinement_write_out_sf_cif(mtz_dir, pdb_dir, tmp_path):
    from torchref.refinement.lbfgs_refinement import LBFGSRefinement

    ref = LBFGSRefinement(
        data_file=str(mtz_dir / "1DAW.mtz"),
        pdb=str(pdb_dir / "1DAW.pdb"),
        device=torch.device("cpu"),
    )
    out = tmp_path / "refined-sf.cif"
    ref.write_out_sf_cif(str(out))
    assert out.exists()

    _, rblock = _cif_to_rs(out)
    tags = set(rblock.column_labels())
    assert {"F_meas_au", "F_meas_sigma_au", "status", *MODEL_CIF_TAGS} <= tags
    reloaded = _load_cif(out)
    assert len(reloaded.hkl) == len(ref.reflection_data.hkl)
