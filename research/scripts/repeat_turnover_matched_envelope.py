"""Measure four-isotopomer, monoisotopic and combined recovery on identical physical mixtures."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_turnover_colorado_mixture import estimates
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz

KEY = ["sequence", "charge"]


def matched_estimates(mono, envelope, calibrators):
    for frame in (mono, envelope):
        if frame.duplicated([*KEY, "proportion"]).any():
            raise ValueError("Duplicate physical precursor/mixture")
    anchors = (
        envelope.pivot(index=KEY, columns="proportion", values="fs_d2o")[[0, 100]]
        .rename(columns={0: "zero_fs", 100: "full_fs"})
        .dropna()
    )
    rows = mono.merge(envelope, on=[*KEY, "proportion"], validate="one_to_one").merge(
        anchors, on=KEY, validate="many_to_one"
    )
    scale = pd.DataFrame(
        {
            k: calibrators[k]
            for k in (*KEY, "zero_m0", "expected", "pure_standard", "half_blend")
        }
    )
    rows = rows.merge(scale, on=KEY, validate="many_to_one")
    rows = rows.loc[
        rows.proportion.between(0, 100, inclusive="neither")
        & np.isfinite(rows[["m0_obs", "fs_d2o"]]).all(axis=1)
    ].reset_index(drop=True)
    predictors = estimates(
        rows.m0_obs.to_numpy(),
        rows.zero_m0.to_numpy(),
        {
            k: rows[v].to_numpy()
            for k, v in (
                ("sequence", "expected"),
                ("pure_standard", "pure_standard"),
                ("half_blend", "half_blend"),
            )
        },
    )
    span = rows.full_fs - rows.zero_fs
    adjusted = rows.fs_d2o.copy()
    ok = span >= 0.1
    adjusted.loc[ok] = (rows.fs_d2o[ok] - rows.zero_fs[ok]) / span[ok]
    predictors["published_envelope"] = 1 - rows.fs_d2o.to_numpy()
    predictors["envelope_adjusted"] = 1 - adjusted.to_numpy()
    for tag, name in (
        ("pure_and_published", "published_envelope"),
        ("pure_and_adjusted", "envelope_adjusted"),
    ):
        predictors[tag] = (predictors["pure_standard"] + predictors[name]) / 2
    return rows, predictors


def run(root, line):
    source = root / "source/known_fractions"
    paths = [
        source / f"{line}_benchmark_results_v1.0.0_m0_ma_recovery.csv",
        source / f"{line}_v0.9.0_fs_recovery.csv",
        source / f"{line}_v0.9.0_fs_recovery_summary.json",
    ]
    saved = root / "known_mixture"
    folder = saved / "matched_envelope" / line
    folder.mkdir(parents=True, exist_ok=True)
    if line == "cm" and not paths[1].is_file():
        save_json(
            folder / "scores.json",
            {
                "line": line,
                "available": False,
                "reason": "No cm fs_recovery.csv in the pinned author repository",
            },
        )
        return
    args = json.loads(paths[2].read_text())["args"]
    if args["n_iso"] != 4 or args["r2_min"] != 0.95:
        raise ValueError("Unexpected author four-isotope recovery protocol")
    calibrator = (
        saved if line == "ipsc" else saved / line
    ) / "calibrators_by_precursor.npz"
    mono = pd.read_csv(paths[0], usecols=[*KEY, "proportion", "m0_obs"])
    env = pd.read_csv(paths[1], usecols=[*KEY, "proportion", "fs_d2o"])
    with np.load(calibrator) as z:
        rows, bank = matched_estimates(mono, env, z)
    names = list(bank)
    values = np.column_stack(list(bank.values()))
    observed = (1 - rows.proportion.to_numpy() / 100)[:, None]
    cells = {}
    for mode, p in (("bounded", np.clip(values, 0, 1)), ("native_range", values)):
        mean = {}
        for pct in sorted(rows.proportion.unique()):
            select = rows.proportion == pct
            loss = abs(p[select] - observed[select]).mean(0)
            mean[str(pct)] = dict(zip(names, loss.tolist(), strict=True))
        cells[mode] = {
            "per_mixture_mae": mean,
            "equal_mixture_mae": pd.DataFrame(mean).mean(1).to_dict(),
        }
    numeric = folder / "predictions.npz"
    save_npz(
        numeric,
        {
            "sequence": rows.sequence.to_numpy(dtype=str),
            "charge": rows.charge.to_numpy(),
            "proportion": rows.proportion.to_numpy(),
            "names": np.array(names),
            "values": values,
        },
    )
    save_json(
        folder / "scores.json",
        {
            "line": line,
            "available": True,
            "paired_rows": len(rows),
            "paired_precursors": len(rows[KEY].drop_duplicates()),
            "monoisotopic_source_precursors": len(mono[KEY].drop_duplicates()),
            "author_curated_precursors": len(env[KEY].drop_duplicates()),
            "rows_per_mixture": {
                str(k): int(v) for k, v in rows.groupby("proportion").size().items()
            },
            "source_sha256": {p.name: digest(p) for p in [*paths, calibrator]},
            "predictions_sha256": digest(numeric),
            "scores": cells,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("line", choices=["ipsc", "ac16", "cm"])
    args = cli.parse_args()
    run(args.root, args.line)
