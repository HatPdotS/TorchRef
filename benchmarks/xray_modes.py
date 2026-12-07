"""Compare X-ray target modes by refining deposited structures from AlphaFold starts.

Three subcommands, run in order:

``manifest``
    Walk a dataset root, pair each reflection file with its AlphaFold model by PDB id,
    and record whether the reflection file carries an intensity column.
``run``
    Refine one structure of the manifest under every requested mode and write one JSON
    record per (structure, mode, repeat). Meant as the body of a SLURM array task, one
    task per structure, so the modes of a structure share a node and their wall times
    are comparable. Finished records are skipped, so a resubmitted array resumes.
``report``
    Collect the records into per-structure and paired tables: R-free differences between
    modes, split by resolution and by the fraction of weak and of negative intensities,
    with the run-to-run noise taken from the repeated structures.

R-factors are on amplitudes for every mode, so they are comparable across the amplitude
and intensity rows of the target table.
"""

import argparse
import json
import math
import re
import sys
import time
import traceback
from pathlib import Path

DEFAULT_MODES = ("ml", "ml_full", "ml_i", "nll_i")
REFLECTION_SUFFIXES = (".mtz", "-sf.cif")
ALPHAFOLD_NAME = re.compile(r"(?i)(^|[_\-.])(af|af2|alphafold)([_\-.]|$)")
MODEL_SUFFIXES = (".pdb", ".cif")
INTENSITY_CIF_TAGS = ("_refln.intensity_meas", "_refln.pdbx_I_plus")
RESOLUTION_EDGES = (0.0, 1.5, 2.0, 2.5, 3.0, float("inf"))


def _pdb_id(path: Path) -> str:
    """Upper-case 4-character PDB id a dataset file name starts with."""
    return path.name[:4].upper()


def _has_intensity_column(path: Path) -> bool:
    """Whether a reflection file declares a merged or anomalous intensity column.

    A header-level check; the authoritative one is ``ReflectionData.I`` in ``run``.
    """
    import gemmi

    if path.suffix == ".mtz":
        mtz = gemmi.read_mtz_file(str(path), with_data=False)
        return any(col.type in "JK" for col in mtz.columns)
    block = gemmi.cif.read(str(path)).sole_block()
    return any(block.find_loop(tag) for tag in INTENSITY_CIF_TAGS)


def build_manifest(root: Path, out: Path) -> int:
    """Write the tab-separated manifest of (id, data_file, pdb, has_intensity).

    Parameters
    ----------
    root : Path
        Dataset root, searched recursively.
    out : Path
        Manifest path to write.

    Returns
    -------
    int
        Number of structures that have both a reflection file and an AlphaFold model.
    """
    data, models = {}, {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.name.endswith(REFLECTION_SUFFIXES):
            # An MTZ wins over an SF-mmCIF of the same entry.
            pdb_id = _pdb_id(path)
            if pdb_id not in data or path.suffix == ".mtz":
                data[pdb_id] = path
        elif path.suffix in MODEL_SUFFIXES and ALPHAFOLD_NAME.search(path.stem[4:]):
            models.setdefault(_pdb_id(path), path)

    rows = []
    for pdb_id in sorted(data.keys() & models.keys()):
        try:
            has_i = _has_intensity_column(data[pdb_id])
        except Exception as exc:  # noqa: BLE001 - any unreadable file is skipped
            print(f"{pdb_id}: unreadable reflection file ({exc})", file=sys.stderr)
            continue
        rows.append((pdb_id, data[pdb_id], models[pdb_id], int(has_i)))

    with open(out, "w") as fh:
        fh.write("id\tdata_file\tpdb\thas_intensity\n")
        fh.writelines("\t".join(str(x) for x in row) + "\n" for row in rows)
    n_i = sum(r[3] for r in rows)
    print(f"{len(rows)} structures, {n_i} with intensities -> {out}")
    return len(rows)


def _read_manifest(path: Path, intensity_only: bool = True) -> list[dict]:
    lines = path.read_text().splitlines()
    header = lines[0].split("\t")
    rows = [dict(zip(header, line.split("\t"))) for line in lines[1:] if line]
    if intensity_only:
        rows = [r for r in rows if r["has_intensity"] == "1"]
    return rows


def _intensity_statistics(data) -> dict:
    """Resolution and weak-intensity statistics of a loaded ``ReflectionData``."""
    import torch

    stats = {"d_min": float(data.d_min), "n_reflections": int(data.hkl.shape[0])}
    if data.I is None:
        return stats
    intensity, sigma = data.I, data.I_sigma
    ok = torch.isfinite(intensity) & torch.isfinite(sigma) & (sigma > 0)
    ratio = intensity[ok] / sigma[ok]
    stats.update(
        n_intensities=int(ok.sum()),
        frac_negative=float((ratio < 0).float().mean()),
        frac_weak=float((ratio < 1).float().mean()),
        mean_i_over_sigma=float(ratio.mean()),
    )
    return stats


def refine_once(entry: dict, mode: str, macro_cycles: int) -> dict:
    """Refine one structure under one mode and return its record.

    Parameters
    ----------
    entry : dict
        Manifest row with ``id``, ``data_file`` and ``pdb``.
    mode : str
        X-ray target mode, as accepted by ``--xray-mode``.
    macro_cycles : int
        Number of ``LBFGSRefinement.refine`` macro-cycles.

    Returns
    -------
    dict
        R-factors before and after refinement, wall times in seconds, dataset
        statistics, and ``status`` ``"ok"`` or ``"failed"`` with the traceback. Never
        raises for a failed refinement, so one structure cannot end the array task.
    """
    import torch

    import torchref
    from torchref import LBFGSRefinement

    record = {"id": entry["id"], "mode": mode, "macro_cycles": macro_cycles}
    t0 = time.perf_counter()
    try:
        ref = LBFGSRefinement(
            data_file=entry["data_file"], pdb=entry["pdb"], target_mode=mode
        )
        record.update(_intensity_statistics(ref.reflection_data))
        record["device"] = str(ref.device)
        record["dtype"] = str(torchref.config.get_float_dtype())
        record["n_atoms"] = int(ref.model.xyz().shape[0])
        ref.get_scales()
        r_work, r_free = ref.get_rfactor()
        record.update(rwork_start=float(r_work), rfree_start=float(r_free))
        t1 = time.perf_counter()
        ref.refine(macro_cycles=macro_cycles)
        if ref.device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        r_work, r_free = (float(x) for x in ref.get_rfactor())
        if not (math.isfinite(r_work) and math.isfinite(r_free)):
            raise FloatingPointError("non-finite R-factor after refinement")
        record.update(
            rwork=r_work,
            rfree=r_free,
            gap=r_free - r_work,
            setup_seconds=t1 - t0,
            refine_seconds=t2 - t1,
            status="ok",
        )
    except Exception:  # noqa: BLE001 - every failure is a result to record
        record.update(
            status="failed",
            error=traceback.format_exc(limit=8),
            failed_after_seconds=time.perf_counter() - t0,
        )
    return record


def run_task(
    manifest: Path,
    outdir: Path,
    task: int,
    modes: tuple[str, ...],
    repeats: tuple[int, ...],
    macro_cycles: int,
) -> None:
    """Run every (mode, repeat) of manifest structure ``task`` not already recorded.

    Parameters
    ----------
    manifest : Path
        Manifest from ``build_manifest``; only structures with intensities count.
    outdir : Path
        Record directory; one ``<id>.<mode>.r<repeat>.json`` per run.
    task : int
        Zero-based index into the structures with intensities.
    modes : tuple of str
        Modes to refine under, in order.
    repeats : tuple of int
        Repeat labels. A repeat is an identical rerun; it sizes run-to-run noise.
    macro_cycles : int
        Macro-cycles per refinement.
    """
    entries = _read_manifest(manifest)
    entry = entries[task]
    outdir.mkdir(parents=True, exist_ok=True)
    for repeat in repeats:
        for mode in modes:
            out = outdir / f"{entry['id']}.{mode}.r{repeat}.json"
            if out.exists():
                continue
            record = refine_once(entry, mode, macro_cycles)
            record["repeat"] = repeat
            out.write_text(json.dumps(record, indent=1))
            print(
                f"{entry['id']} {mode} r{repeat}: {record['status']} "
                f"Rwork={record.get('rwork')} Rfree={record.get('rfree')} "
                f"t={record.get('refine_seconds')}",
                flush=True,
            )


def _paired_summary(delta) -> dict:
    """Summary of a series of paired differences (a minus b)."""
    from scipy import stats

    n = len(delta)
    out = {"n": n}
    if n == 0:
        return out
    out.update(
        mean=delta.mean(),
        median=delta.median(),
        sd=delta.std(ddof=1) if n > 1 else float("nan"),
        a_lower=int((delta < 0).sum()),
        b_lower=int((delta > 0).sum()),
    )
    out["sem"] = out["sd"] / n**0.5 if n > 1 else float("nan")
    nonzero = delta[delta != 0]
    out["wilcoxon_p"] = (
        float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) >= 6 else float("nan")
    )
    return out


def report(outdir: Path, pairs: tuple[tuple[str, str], ...]) -> None:
    """Print the comparison tables and write them as CSV beside the records.

    Parameters
    ----------
    outdir : Path
        Record directory written by ``run_task``. Receives ``per_structure.csv``,
        ``noise.csv`` and ``paired.csv``.
    pairs : tuple of (str, str)
        Mode pairs ``(a, b)``; differences are reported as ``a - b``, so a negative
        R-free difference favours ``a``.
    """
    import pandas as pd

    pd.set_option("display.width", 200, "display.max_rows", 500)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")

    records = [json.loads(p.read_text()) for p in sorted(outdir.glob("*.r*.json"))]
    runs = pd.DataFrame(records)
    failed = runs[runs.status != "ok"]
    ok = runs[runs.status == "ok"]
    print(f"{len(runs)} runs, {len(failed)} failed, {ok.id.nunique()} structures\n")
    if len(failed):
        print("Failures (last traceback line):")
        for _, row in failed.iterrows():
            last = row.error.strip().splitlines()[-1]
            print(f"  {row.id} {row['mode']} r{row.repeat}: {last}")
        print()

    # Run-to-run noise: within-(structure, mode) spread over identical reruns.
    spread = ok.groupby(["id", "mode"]).rfree.agg(["count", "std"])
    spread = spread[spread["count"] > 1]
    noise = spread.groupby("mode")["std"].agg(
        n_structures="count", median_sd="median", max_sd="max"
    )
    noise.to_csv(outdir / "noise.csv")
    print("Run-to-run SD of R-free over identical reruns:")
    print(noise if len(noise) else "  (no repeated runs)", "\n")

    per = ok.groupby(["id", "mode"])[["rwork", "rfree", "gap", "refine_seconds"]].mean()
    per = per.unstack("mode")
    meta_cols = ["d_min", "frac_weak", "frac_negative", "mean_i_over_sigma", "n_atoms"]
    meta = ok.groupby("id")[meta_cols].first()
    table = meta.join(per.set_axis([f"{m}_{c}" for c, m in per.columns], axis=1))
    table.to_csv(outdir / "per_structure.csv")
    print("Per-structure R-free:")
    print(meta[["d_min", "frac_weak", "frac_negative"]].join(per["rfree"]), "\n")
    print("Mean over structures:")
    print(ok.groupby("mode")[["rwork", "rfree", "gap", "refine_seconds"]].mean(), "\n")

    resolution_bin = pd.cut(meta.d_min, list(RESOLUTION_EDGES), right=False)
    splits = {"all": pd.Series("all", index=meta.index), "d_min": resolution_bin}
    for column in ("frac_weak", "frac_negative"):
        if meta[column].nunique() >= 3:
            splits[column] = pd.qcut(meta[column], 3, duplicates="drop")

    rows = []
    for a, b in pairs:
        if a not in per["rfree"] or b not in per["rfree"]:
            continue
        for metric in ("rfree", "rwork", "gap"):
            delta = (per[metric][a] - per[metric][b]).dropna()
            for split_name, groups in splits.items():
                for group, ids in delta.groupby(
                    groups.reindex(delta.index)
                ).groups.items():
                    summary = _paired_summary(delta.loc[ids])
                    rows.append(
                        {
                            "pair": f"{a} - {b}",
                            "metric": metric,
                            "split": split_name,
                            "group": str(group),
                            **summary,
                        }
                    )
    paired = pd.DataFrame(rows)
    paired.to_csv(outdir / "paired.csv", index=False)
    print("Paired differences (negative favours the first mode of the pair):")
    print(paired.to_string(index=False))


def main(argv=None) -> None:
    """Command-line entry point; see the module docstring for the subcommands."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("manifest", help="pair reflection files with AlphaFold models")
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)

    p = sub.add_parser("count", help="print the number of structures with intensities")
    p.add_argument("manifest", type=Path)

    p = sub.add_parser("run", help="refine one manifest structure under every mode")
    p.add_argument("manifest", type=Path)
    p.add_argument("outdir", type=Path)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--modes", default=",".join(DEFAULT_MODES))
    p.add_argument("--repeats", default="0", help="comma-separated repeat labels")
    p.add_argument("--macro-cycles", type=int, default=5)

    p = sub.add_parser("report", help="tabulate the records")
    p.add_argument("outdir", type=Path)
    p.add_argument("--pairs", default="ml_i:ml_full,ml_i:ml,ml_full:ml,nll_i:ml_i")

    args = parser.parse_args(argv)
    if args.command == "manifest":
        build_manifest(args.root, args.out)
    elif args.command == "count":
        print(len(_read_manifest(args.manifest)))
    elif args.command == "run":
        run_task(
            args.manifest,
            args.outdir,
            args.task,
            tuple(args.modes.split(",")),
            tuple(int(r) for r in args.repeats.split(",")),
            args.macro_cycles,
        )
    else:
        report(args.outdir, tuple(tuple(p.split(":")) for p in args.pairs.split(",")))


if __name__ == "__main__":
    main()
