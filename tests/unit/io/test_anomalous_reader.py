"""Reader-level anomalous (Bijvoet) ingestion + friedel_merged gating.

Covers:
  * A normal merged MTZ loads with friedel_merged=True and unchanged rows.
  * An MTZ carrying F(+)/F(-) columns is auto-stacked into explicit signed-HKL
    Bijvoet pairs: friedel_merged=False, ~doubled rows, friedel_flags populated,
    Friedel mates share one R-free flag, and centrics are not duplicated.
  * Merged columns beside F(+)/F(-) or I(+)/I(-) never supply the pairs' values.
  * ModelFT.apply_bijvoet round-trips through state_dict (it is a buffer).
"""

import collections

import numpy as np
import pytest
import reciprocalspaceship as rs
import torch

from torchref.io.datasets.reflection_data import ReflectionData
from torchref.model.model_ft import ModelFT


@pytest.fixture
def anomalous_two_column_mtz(mtz_dir, tmp_path):
    """1DAW reflections written with F(+)/F(-) (two-column anomalous) columns."""
    ds = rs.read_mtz(str(mtz_dir / "1DAW.mtz"))
    amp = next(c for c in ds.columns if ds.dtypes[c].mtztype == "F")
    sig = next((c for c in ds.columns if ds.dtypes[c].mtztype == "Q"), None)
    cols = [amp] + ([sig] if sig else [])
    keep = cols + [c for c in ds.columns if ds.dtypes[c].mtztype == "I"]
    unst = ds[keep].unstack_anomalous(columns=cols)
    out = tmp_path / "anom_two_column.mtz"
    unst.write_mtz(str(out))
    return str(out), len(ds)


def test_merged_mtz_default(mtz_dir):
    """A plain merged MTZ: friedel_merged=True, no signed-HKL expansion."""
    d = ReflectionData()
    d.load_mtz(str(mtz_dir / "1DAW.mtz"))
    assert d.friedel_merged is True
    assert torch.equal(d._hkl_for_sf(), d.hkl)
    assert not bool(d.friedel_flags.any())


def test_anomalous_mtz_unstacked(anomalous_two_column_mtz):
    path, n_merged = anomalous_two_column_mtz
    d = ReflectionData()
    d.load_mtz(path)

    # Stacked into Bijvoet pairs.
    assert d.friedel_merged is False
    # More rows than the merged ASU, but no more than 2x (centrics not split).
    assert n_merged < len(d.hkl) <= 2 * n_merged
    # The minus mates are flagged and carry the negated signed HKL.
    assert bool(d.friedel_flags.any())
    sf = d._hkl_for_sf()
    assert torch.equal(sf[d.friedel_flags], -d.hkl[d.friedel_flags])
    assert torch.equal(sf[~d.friedel_flags], d.hkl[~d.friedel_flags])


def test_anomalous_opt_out_forces_merged(anomalous_two_column_mtz, mtz_dir):
    """anomalous=False forces a merged load even when (+)/(-) columns are present."""
    path, n_merged = anomalous_two_column_mtz

    merged = ReflectionData()
    merged.load_mtz(path, anomalous=False)
    assert merged.friedel_merged is True
    assert len(merged.hkl) == n_merged  # back to one row per ASU reflection
    assert merged.F is not None and len(merged.F) == len(merged.hkl)
    assert not bool(merged.friedel_flags.any())

    # anomalous=True keeps the Bijvoet pairs (same as the auto default here).
    forced = ReflectionData()
    forced.load_mtz(path, anomalous=True)
    assert forced.friedel_merged is False
    assert len(forced.hkl) > n_merged


def test_a_pinned_merged_column_loads_merged_data(mtz_dir, tmp_path):
    """Pinning the merged FP beside I(+)/I(-) loads FP's merged rows; without the
    pin the intensity pairs are still stacked."""
    ds = rs.read_mtz(str(mtz_dir / "1DAW.mtz"))
    path = str(tmp_path / "fp_beside_anomalous_i.mtz")
    ds.unstack_anomalous(columns=["I", "SIGI"]).write_mtz(path)
    pins = {"F": "FP", "SIGF": "SIGFP"}
    plain = ReflectionData()
    plain.load_mtz(str(mtz_dir / "1DAW.mtz"), column_names=pins)

    pinned = ReflectionData()
    pinned.load_mtz(path, column_names=pins)
    unpinned = ReflectionData()
    unpinned.load_mtz(path)

    assert pinned.friedel_merged is True
    assert len(pinned.hkl) == len(ds) == 23356
    torch.testing.assert_close(pinned.F, plain.F, rtol=0, atol=0)
    assert unpinned.friedel_merged is False
    assert len(unpinned.hkl) > len(ds)


def _write_pairs(mtz_dir, path, paired, merged=()):
    """1DAW with a 10 % Bijvoet difference in the ``paired`` columns' amplitudes.

    ``paired`` is ``"F"`` or ``"I"``; ``merged`` names the columns of the deposited
    file kept beside the pairs. SF-mmCIF when ``path`` ends in ``.cif``.
    """
    ds = rs.read_mtz(str(mtz_dir / "1DAW.mtz"))
    data, sigma = ("FP", "SIGFP") if paired == "F" else ("I", "SIGI")
    value, sig = (ds[c].to_numpy(dtype=np.float32) for c in (data, sigma))
    power = 1 if paired == "F" else 2
    types = ("G", "L") if paired == "F" else ("K", "M")
    out = ds[["FreeR_flag", *merged]].copy()
    for sign, factor in (("+", 1.05), ("-", 0.95)):
        out[f"{paired}({sign})"] = rs.DataSeries(
            value * factor**power, index=ds.index, dtype=types[0]
        )
        out[f"SIG{paired}({sign})"] = rs.DataSeries(sig, index=ds.index, dtype=types[1])
    if str(path).endswith(".cif"):
        _write_sf_cif(out, path)
    else:
        out.write_mtz(str(path))
    return str(path)


def _write_sf_cif(ds, path):
    tags = {
        "FP": "F_meas_au",
        "SIGFP": "F_meas_sigma_au",
        "I": "intensity_meas",
        "SIGI": "intensity_sigma",
        **{
            f"{s}{k}({c})": f"pdbx_{k}_{n}{'_sigma' if s else ''}"
            for k in "FI"
            for s in ("", "SIG")
            for c, n in (("+", "plus"), ("-", "minus"))
        },
    }
    columns = [c for c in ds.columns if c in tags]
    names = ("length_a", "length_b", "length_c")
    names += ("angle_alpha", "angle_beta", "angle_gamma")
    lines = ["data_test"]
    lines += [f"_cell.{n} {v}" for n, v in zip(names, ds.cell.parameters)]
    lines += [f"_symmetry.space_group_name_H-M '{ds.spacegroup.hm}'", "loop_"]
    lines += [f"_refln.index_{i}" for i in "hkl"]
    lines += [f"_refln.{tags[c]}" for c in columns]
    values = ds[columns].to_numpy(dtype=np.float32, na_value=np.nan)
    for hkl, row in zip(ds.get_hkls(), values):
        cells = [str(i) for i in hkl]
        cells += [f"{v:.4f}" if np.isfinite(v) else "?" for v in row]
        lines.append(" ".join(cells))
    path.write_text("\n".join(lines) + "\n")


def _bijvoet_ratio(d):
    """Mean |F(+) - F(-)| / F over the strong pairs, where French-Wilson leaves
    ``sqrt(I)`` nearly alone."""
    valid = d.masks()
    plus, minus = {}, {}
    rows = zip(d.hkl.tolist(), d.friedel_flags.tolist(), valid.tolist(), d.F.tolist())
    for hkl, is_minus, ok, f in rows:
        if ok:
            (minus if is_minus else plus)[tuple(hkl)] = f
    pairs = np.array([(plus[h], minus[h]) for h in plus.keys() & minus.keys()])
    mean = pairs.mean(axis=1)
    strong = mean > np.median(mean)
    assert strong.sum() > 5000
    return float((np.abs(pairs[:, 0] - pairs[:, 1]) / mean)[strong].mean())


_MERGED = {"F": ("I", "SIGI", "FP", "SIGFP"), "I": ("FP", "SIGFP", "I", "SIGI")}


@pytest.mark.parametrize("suffix", ["mtz", "cif"])
@pytest.mark.parametrize("paired", ["F", "I"])
def test_merged_columns_do_not_replace_the_pairs(mtz_dir, tmp_path, paired, suffix):
    """The Bijvoet difference of the paired columns is loaded whatever merged
    amplitudes and intensities the file has beside them."""
    path = _write_pairs(mtz_dir, tmp_path / f"p.{suffix}", paired, _MERGED[paired])
    d = ReflectionData()
    d.load_mtz(path) if suffix == "mtz" else d.load_cif(path)

    assert d.friedel_merged is False
    assert (d.I is None) == (paired == "F")
    assert _bijvoet_ratio(d) == pytest.approx(0.10, abs=0.005)


def test_paired_intensities_win_over_a_merged_amplitude(mtz_dir, tmp_path):
    """``french_wilson=False`` asks for amplitude columns, but a merged FP is no
    amplitude of either mate: the paired intensities are converted instead."""
    path = _write_pairs(mtz_dir, tmp_path / "p.mtz", "I", ("FP", "SIGFP"))
    d = ReflectionData().load_mtz(path, french_wilson=False)

    assert d.intensity_source == "I"
    assert _bijvoet_ratio(d) == pytest.approx(0.10, abs=0.005)


def test_a_merged_load_uses_the_merged_intensities(mtz_dir, tmp_path):
    """``anomalous=False`` keeps the file's own merged intensities in play."""
    path = _write_pairs(mtz_dir, tmp_path / "p.mtz", "F", ("I", "SIGI"))
    plain = ReflectionData().load_mtz(str(mtz_dir / "1DAW.mtz"))
    d = ReflectionData().load_mtz(path, anomalous=False)

    assert d.friedel_merged is True
    torch.testing.assert_close(d.F, plain.F, equal_nan=True)


def test_forcing_pairs_beside_a_pinned_merged_column(mtz_dir, tmp_path, caplog):
    """``anomalous=True`` cannot split a pinned merged column, and says so."""
    path = _write_pairs(mtz_dir, tmp_path / "p.mtz", "F", ("FP", "SIGFP"))
    d = ReflectionData().load_mtz(path, column_names={"F": "FP"}, anomalous=True)

    assert d.friedel_merged is True
    assert "'FP' is a merged column" in caplog.text


@pytest.mark.parametrize("anomalous", [None, False])
def test_a_pair_is_pinned_by_its_common_name(mtz_dir, tmp_path, anomalous):
    """``"I"`` pins I(+)/I(-), read as intensities even under the ``"F"`` key; one
    half of the pair is refused with that hint."""
    path = _write_pairs(mtz_dir, tmp_path / "p.mtz", "I", ("FP", "SIGFP"))
    pins = {"F": "I", "SIGF": "SIGI"}
    d = ReflectionData().load_mtz(path, column_names=pins, anomalous=anomalous)
    assert d.friedel_merged is (anomalous is False)
    assert d.intensity_source == "I" and d.amplitude_source is None

    with pytest.raises(ValueError, match="without the suffix"):
        ReflectionData().load_mtz(path, column_names={"F": "I(+)"}, anomalous=anomalous)


def test_calculated_pairs_are_not_observations(mtz_dir, tmp_path):
    """F-model(+)/F-model(-) beside a merged FP leave the load merged, on FP; pinned,
    they are read as pairs."""
    path = _write_pairs(mtz_dir, tmp_path / "p.mtz", "F", ("FP", "SIGFP"))
    ds = rs.read_mtz(path)
    ds = ds.rename(columns={f"F({s})": f"F-model({s})" for s in "+-"})
    ds.write_mtz(path)

    d = ReflectionData().load_mtz(path)
    assert d.friedel_merged is True and d.amplitude_source == "FP"
    pinned = ReflectionData().load_mtz(path, column_names={"F": "F-model"})
    assert pinned.friedel_merged is False and pinned.amplitude_source == "F-model"


def test_centrics_not_duplicated(anomalous_two_column_mtz):
    path, _ = anomalous_two_column_mtz
    d = ReflectionData()
    d.load_mtz(path)
    centric = d.spacegroup.is_centric(d.hkl)
    # Centric reflections obey Friedel's law and must appear exactly once each.
    canon = [tuple(h) for h in d.hkl[centric].tolist()]
    assert len(canon) == len(set(canon))
    # ... and are never flagged as conjugated mates.
    assert not bool((d.friedel_flags & centric).any())


def test_validate_hkl_matches_bijvoet_mates_by_signed_index(anomalous_two_column_mtz):
    """Mates share a canonical HKL, so aligning on it alone is refused; aligning on
    the signed indices keeps each mate's own amplitude."""
    path, _ = anomalous_two_column_mtz
    d = ReflectionData()
    d.load_mtz(path)
    d.F[d.friedel_flags] *= 0.5
    F, signed = d.F.clone(), d.hkl_anomalous.clone()

    with pytest.raises(ValueError, match="identity_hkl"):
        d.validate_hkl(d.hkl.clone())

    d.validate_hkl(d.hkl.clone(), identity_hkl=signed.clone())
    assert torch.equal(d.F, F)
    assert torch.equal(d.hkl_anomalous, signed)


def _mixed_partition_groups(d, include_validation=False):
    """Canonical ASU indices whose rows disagree about which set they belong to.

    Bijvoet mates share a canonical index, so a non-empty result means a pair was
    split across work/free -- the held-out mate has leaked into the work set.
    """
    cols = [d.rfree_flags.tolist()]
    if include_validation:
        cols.append(d.validation_flags.tolist())
    groups = collections.defaultdict(set)
    for h, *state in zip(map(tuple, d.hkl.tolist()), *cols):
        groups[h].add(tuple(bool(s) for s in state))
    return [h for h, v in groups.items() if len(v) > 1]


def test_rfree_shared_across_mates(anomalous_two_column_mtz):
    """Flags read from the file keep Bijvoet mates in the same set."""
    path, _ = anomalous_two_column_mtz
    d = ReflectionData()
    d.load_mtz(path)
    if d.rfree_flags is None:
        pytest.skip("no R-free flags in source")
    assert _mixed_partition_groups(d) == []


def test_generated_rfree_shared_across_mates(anomalous_two_column_mtz):
    """*Generated* flags keep Bijvoet mates together too.

    The read path gets this for free because rs.stack_anomalous duplicates the
    FreeR column; the generated path has to group by canonical ASU index itself.
    """
    path, _ = anomalous_two_column_mtz
    d = ReflectionData()
    d.load_mtz(path)
    # Guard the premise: this fixture really does carry split Bijvoet pairs.
    assert d.friedel_merged is False
    assert bool(d.friedel_flags.any())

    d.generate_rfree_flags(force=True, seed=0)
    # The seed is part of the provenance: "generated" without it names a draw
    # nobody can reproduce.
    assert d.rfree_source == (
        "Generated (resolution-binned, ASU-grouped, seed 0)"
    )
    assert bool((d.rfree_flags == 0).any())  # a free set actually exists
    assert _mixed_partition_groups(d) == []


def test_generated_validation_set_shared_across_mates(anomalous_two_column_mtz):
    """The free/validation carve-out must not re-split Bijvoet pairs."""
    path, _ = anomalous_two_column_mtz
    d = ReflectionData()
    d.load_mtz(path)
    d.generate_rfree_flags(force=True, seed=0)
    d.generate_validation_set(val_fraction_of_free=0.5, seed=0)

    assert bool(d.validation_flags.any())
    assert _mixed_partition_groups(d, include_validation=True) == []


def test_write_auto_anomalous_from_merge_state(
    anomalous_two_column_mtz, mtz_dir, pdb_dir, tmp_path
):
    """write_mtz() with anomalous=None picks the layout from friedel_merged."""
    path, _ = anomalous_two_column_mtz

    def written_columns(in_mtz, apply_bijvoet):
        d = ReflectionData()
        d.load_mtz(in_mtz)
        model = ModelFT(
            max_res=2.0, wavelength=1.54, apply_bijvoet=apply_bijvoet
        )
        model.load_pdb(str(pdb_dir / "1DAW.pdb"))
        with torch.no_grad():
            fcalc = d.structure_factors(model)
        out = tmp_path / "auto_out.mtz"
        d.write_mtz(str(out), fcalc=fcalc)  # anomalous=None -> auto
        return set(rs.read_mtz(str(out)).columns)

    # Unmerged input -> anomalous (+/-) columns emitted automatically.
    anom_cols = written_columns(path, apply_bijvoet=True)
    assert {"F-obs(+)", "F-obs(-)", "F-model(+)", "F-model(-)"} <= anom_cols

    # Merged input -> legacy layout, no (+/-) columns.
    merged_cols = written_columns(str(mtz_dir / "1DAW.mtz"), apply_bijvoet=False)
    assert "F-obs(+)" not in merged_cols


def test_from_tensors_friedel_merged(mtz_dir):
    """from_tensors auto-detects merge state and honors an explicit override."""
    from torchref.symmetry import Cell, SpaceGroup

    ds = rs.read_mtz(str(mtz_dir / "1DAW.mtz"))
    cell = Cell(
        [ds.cell.a, ds.cell.b, ds.cell.c, ds.cell.alpha, ds.cell.beta, ds.cell.gamma]
    )
    sg = SpaceGroup(ds.spacegroup.hm)
    amp = next(c for c in ds.columns if ds.dtypes[c].mtztype == "F")
    sig = next(c for c in ds.columns if ds.dtypes[c].mtztype == "Q")

    def tensors(dataset):
        hkl = torch.tensor(
            dataset.reset_index()[["H", "K", "L"]].to_numpy().astype("int32")
        )
        F = torch.tensor(dataset[amp].to_numpy().astype("float32"))
        S = torch.tensor(dataset[sig].to_numpy().astype("float32"))
        R = torch.ones(len(F), dtype=torch.bool)
        return hkl, F, S, R

    # Merged ASU input -> auto-detects merged.
    hkl, F, S, R = tensors(ds)
    rd = ReflectionData.from_tensors(hkl, F, S, cell, sg, rfree_flags=R)
    assert rd.friedel_merged is True

    # Stacked (+h/-h) input -> auto-detects unmerged.
    st = ds[[amp, sig]].stack_anomalous()
    hkl_s, F_s, S_s, R_s = tensors(st)
    rd_s = ReflectionData.from_tensors(
        hkl_s, F_s, S_s, cell, sg, rfree_flags=R_s
    )
    assert rd_s.friedel_merged is False
    assert bool(rd_s.friedel_flags.any())

    # Explicit override wins over auto-detection.
    rd_o = ReflectionData.from_tensors(
        hkl, F, S, cell, sg, rfree_flags=R, friedel_merged=False
    )
    assert rd_o.friedel_merged is False


def test_apply_bijvoet_buffer_roundtrips(pdb_dir):
    # Defaults off (merged behavior); on when requested. The flag is a registered
    # buffer, so it appears in state_dict and is carried by copy().
    assert bool(ModelFT().anomalous_bijvoet) is False

    model = ModelFT(max_res=2.0, wavelength=1.54, apply_bijvoet=True)
    model.load_pdb(str(pdb_dir / "1DAW.pdb"))
    assert bool(model.anomalous_bijvoet) is True
    assert "anomalous_bijvoet" in model.state_dict()
    assert bool(model.copy().anomalous_bijvoet) is True
