"""Independently replay the sealed NIH red-cell forecasting matrix, then score its target."""

import argparse
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from repeat_erythrocyte_dpg_issue import digest
from repeat_erythrocyte_dpg_nih import SHEET, collection_day
from repeat_erythrocyte_dpg_review import gain_bounds
from scipy.stats import binomtest


def concentrations(book, roster, days):
    # The independent reader requests exactly the ranges belonging to the permitted
    # acquisition days. Match the retained analyte to both the tag and instrument ID.
    workbook = load_workbook(book, read_only=True, data_only=True)
    sheet = workbook[SHEET]
    values = {}
    for day in days:
        permitted = {int(row[str(day)][2:]): name for name, row in roster.items()}
        for number, record in enumerate(
            sheet.iter_rows(
                min_row=min(permitted),
                max_row=max(permitted),
                max_col=36,
                values_only=True,
            ),
            min(permitted),
        ):
            if number in permitted:
                name = permitted[number]
                assert record[1:3] == (name, "HS")
                assert collection_day(record[0], record[3]) == day
                values[name, day] = record[35]
    workbook.close()
    return values


def replay(folder, book, historical):
    seal = json.loads((folder / "joint_seal.json").read_text())
    for name, value in seal["files"].items():
        assert digest(folder.parent / name) == value
    index = json.loads((folder / "sample_addresses.json").read_text())
    prefix = json.loads((folder / "prefixes.json").read_text())
    early = concentrations(book, index, (0, 7))
    with np.load(folder / "forecasts.npz", allow_pickle=False) as bank:
        ids, names, values = (
            bank["ids"].tolist(),
            bank["names"].tolist(),
            bank["values"].copy(),
        )
    assert ids == sorted(index) == sorted(prefix)
    assert len(set(names)) == len(names)
    assert np.isfinite(values).all() and (values >= 0).all()
    # Use the independent, previously signed F63 total-state trajectories for all
    # seven turnover values, never the alternative readout calculation's output.
    import math

    project = []
    for ident in ids:
        ratio = early[ident, 7] / early[ident, 0]
        np.testing.assert_allclose(prefix[ident], [0, 7, 14, ratio], rtol=0, atol=1e-14)
        mass = []
        next_week = []
        for t in (0.25, 0.5, 1, 2, 4, 8, 16):
            path = historical / f"traces/t{t:g}_ph1_g0.json"
            amounts = json.loads(path.read_text())["amount"]
            mass.append(
                math.exp(
                    -0.5 * math.log2(t) ** 2
                    - 0.5 * (math.log(ratio * amounts["0"] / amounts["7"]) / 0.25) ** 2
                )
            )
            next_week.append(amounts["14"] / amounts["7"])
        pred = math.fsum(w * v for w, v in zip(mass, next_week)) / math.fsum(mass)
        project.append(
            math.exp(0.5 * math.log(pred) + 0.5 * 7 * seal["prior_daily_log_rate"])
        )
    gap = np.max(np.abs(np.array(project) - values[names.index("project")]))
    assert gap < 1e-8
    return (
        seal,
        index,
        ids,
        names,
        values,
        {
            "protocol_and_source_hashes_verified": len(seal["files"]),
            "individual_scalar_replay_max": float(gap),
            "units": len(ids),
            "seal_sha256": digest(folder / "joint_seal.json"),
        },
    )


def review(folder, book, historical, release):
    seal, index, ids, names, values, checks = replay(folder, book, historical)
    cert = folder / "pre_release_replay.json"
    if not release:
        cert.write_text(json.dumps(checks, indent=2) + "\n")
        return
    assert json.loads(cert.read_text()) == checks
    # A signed, verified external cut must physically exist before scoring.
    archive = json.loads((folder / "verified_issue_copy.json").read_text())
    assert (
        archive["seal_sha256"] == checks["seal_sha256"]
        and Path(archive["path"]).is_dir()
    )
    sample = concentrations(book, index, (7, 14))
    outcomes = []
    for ident in ids:
        raw = sample[ident, 14]
        if isinstance(raw, (int, float)) and np.isfinite(raw):
            if raw < 0:
                raise ValueError("Negative concentration")
            outcomes.append(raw / sample[ident, 7])
        else:
            outcomes.append(float("nan"))
    target = np.array(outcomes)
    valid = np.isfinite(target)
    assert valid.any()
    pred = values[names.index("project")]
    permitted = [
        i
        for i, n in enumerate(names)
        if n != "project" and not n.startswith("clock_sensitivity/")
    ]
    error = np.abs(values[:, valid] - target[valid])
    mae = error.mean(axis=1)
    best = min(permitted, key=lambda i: mae[i])
    lower, upper = gain_bounds(pred, values, target)
    rng = np.random.default_rng(6614)
    draws = rng.integers(len(ids), size=(10000, len(ids)))
    # Matrix of donor multiplicities avoids allocating one 10000 x n x methods array.
    counts = np.array([np.bincount(d, minlength=len(ids)) for d in draws]) / len(ids)
    lo_draws = counts @ lower.T
    hi_draws = counts @ upper.T

    def interval(x, y):
        return [float(np.quantile(x, 0.025)), float(np.quantile(y, 0.975))]

    table = {}
    for i, name in enumerate(names):
        table[name] = {
            "quantified_MAE": float(mae[i]),
            "all_gain_bounds": [float(lower[i].mean()), float(upper[i].mean())],
            "paired_95": interval(lo_draws[:, i], hi_draws[:, i]),
        }
    delta = error[best] - error[names.index("project")]
    wins = int((delta > 0).sum())
    ties = int((delta == 0).sum())
    losses = int((delta < 0).sum())
    report = {
        "new_donor_cohorts": 1,
        "reused_assay_team": "Athens/Colorado",
        "n": len(ids),
        "quantified": int(valid.sum()),
        "methods": len(names),
        "strongest": names[best],
        "strongest_ties": [names[i] for i in permitted if mae[i] == mae[best]],
        "hardest_gain_bounds": [
            float(lower[permitted].mean(axis=1).min()),
            float(upper[permitted].mean(axis=1).min()),
        ],
        "reselected_95": interval(
            lo_draws[:, permitted].min(axis=1), hi_draws[:, permitted].min(axis=1)
        ),
        "wins_ties_losses": [wins, ties, losses],
        "sign_test_two_sided": (
            float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0
        ),
        "units": [
            {
                "id": k,
                "day14_day7": float(target[j]) if valid[j] else None,
                "project": float(pred[j]),
                "strongest": float(values[best, j]),
                "gain_bounds": [float(lower[best, j]), float(upper[best, j])],
            }
            for j, k in enumerate(ids)
        ],
        "scores": table,
        "checks": checks,
    }
    (folder / "scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("book", type=Path)
    cli.add_argument("historical", type=Path)
    cli.add_argument("--release", action="store_true")
    args = cli.parse_args()
    review(args.folder, args.book, args.historical, args.release)
