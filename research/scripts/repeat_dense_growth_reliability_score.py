"""Score the two prospectively named growth hypotheses on the full expanded comparison field."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_dense_growth_score import balanced_loss, bootstrap, EPS, group_truth, sha

ALPHA = 0.05 / (23 * 24 * 2)
SENSITIVITY = 0.05 / (23 * 24 * 25)


def intervals(delta):
    q = np.quantile(delta, [SENSITIVITY, ALPHA, 0.025, 0.975])
    return dict(
        zip(("all_25_lower", "adjusted_lower", "lower95", "upper95"), map(float, q))
    )


def decision(point, draws, distinct, j, names):
    distinct = np.asarray(distinct, bool).copy()
    distinct[j] = False
    other = np.arange(len(names)) != j
    gains = draws - draws[:, j : j + 1]
    rival = int(np.argmin(np.where(other, point, np.inf)))
    return {
        "nominee": names[j],
        "mae": float(point[j]),
        "rank": int(1 + np.sum(point < point[j] - EPS)),
        "strongest_other": names[rival],
        "strongest_other_mae": float(point[rival]),
        "ties": [names[k] for k in np.flatnonzero(other & ~distinct)],
        "all_other": intervals(gains[:, other].min(axis=1)),
        "distinct": (
            intervals(gains[:, distinct].min(axis=1)) if distinct.any() else None
        ),
        "paired_fixed_strongest": intervals(gains[:, rival]),
        "draws": len(draws),
    }


def run(stage, source):
    out = stage / "development_extension"
    cut = stage / "f23_joint_numeric_seal.json"
    seal = json.loads(cut.read_text())
    released = json.loads((source / "f23_physical_release.json").read_text())
    late = source / "late_nuclear_counts.csv"
    if (
        sha(cut) != released["joint_forecast_sha256"]
        or sha(late) != released["late_physical_sha256"]
    ):
        raise ValueError("Invalid joint disclosure")
    new = json.loads((out / "issue.json").read_text())
    g = group_truth(
        pd.read_csv(source / "target_groups.csv", float_precision="round_trip"),
        pd.read_csv(late, float_precision="round_trip"),
    )
    parts = []
    names = []
    for name in (
        seal["forecast"],
        seal["partial_forecast"],
        "development_extension/forecasts.npz",
    ):
        path = stage / name
        if sha(path) != seal["files"][name]:
            raise ValueError("Invalid scientific bank")
        with np.load(path) as bank:
            if not np.array_equal(bank["group_id"], g.group_id):
                raise ValueError("Mismatch in issued group registry")
            names.extend(bank["names"].tolist())
            parts.append(bank["values"])
    values = np.concatenate(parts).T
    if len(set(names)) != len(names):
        raise ValueError("Ambiguous competitive field")
    hypotheses = [seal["nominee"], new["nominee"]]

    def labs(n):
        sites = {}
        for site, q in g[g.role.eq("primary") & g.count72.notna()].groupby(
            "site", sort=True
        ):
            p = values[q.index]
            ok = np.isfinite(p).all(axis=0)
            p = p[:, ok]
            fields = np.asarray(names)[ok].tolist()
            size = len(fields)
            changes = abs(p - q.observed_log2_change.to_numpy()[:, None])
            counts = abs(
                np.maximum(0, (q.count48.to_numpy()[:, None] + 1) * np.exp2(p) - 1)
                - q.count72.to_numpy()[:, None]
            )
            losses = np.column_stack([changes, counts])
            pts = balanced_loss(q, losses)
            mode = "exact_cultures" if site == "London-PARP" else "crossed"
            # One immutable set of resamples covers both hypotheses and both scoring scales.
            draws = bootstrap(q, losses, mode, n)
            entry = {
                "groups": len(q),
                "methods": size,
                "ranking_log2": [
                    (fields[i], float(pts[i]))
                    for i in np.argsort(pts[:size], kind="stable")
                ],
            }
            for hypothesis in hypotheses:
                j = fields.index(hypothesis)
                distinct = np.any(abs(p - p[:, j : j + 1]) > EPS, axis=0)
                entry[hypothesis] = {
                    key: decision(
                        pts[i : i + size], draws[:, i : i + size], distinct, j, fields
                    )
                    for key, i in (("log2", 0), ("absolute_count", size))
                }
            sites[site] = entry
        return sites

    sites = labs(100000)

    def superior(m):
        return len(sites) == 2 and all(
            r[m]["log2"]["all_other"]["adjusted_lower"] > 0 for r in sites.values()
        )

    if any(superior(m) for m in hypotheses):
        sites = labs(1000000)
    conclusion = {
        "nominees": hypotheses,
        "alpha": ALPHA,
        "all25_sensitivity_alpha": SENSITIVITY,
        "all_site_success": {m: superior(m) for m in hypotheses},
        "joint_seal_sha256": sha(cut),
        "secondary_issue_sha256": sha(out / "issue.json"),
        "sites": sites,
    }
    (out / "scores.json").write_text(
        json.dumps(conclusion, indent=2, allow_nan=False) + "\n"
    )
    return conclusion


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("source", type=Path)
    a = cli.parse_args()
    print(run(a.stage, a.source)["all_site_success"])
