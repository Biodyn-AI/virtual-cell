"""Review prespecified mechanisms, decline forecasts and alternate native nuclear measurements."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_three_clock_release import ALPHA, NOMINEE, verify


def events(start, observed, predicted, ratio):
    positive = start > 0
    hit = observed <= ratio * start
    flag = predicted <= ratio * start
    return {
        "originally_positive": int(positive.sum()),
        "observed": int((hit & positive).sum()),
        "detected": int((flag & hit & positive).sum()),
        "false_alarms": int((flag & ~hit & positive).sum()),
    }


def component(differences, dates):
    days = np.unique(dates)
    avg = np.array([differences[dates == d].mean() for d in days])
    draws = np.array(list(itertools.product(range(len(days)), repeat=len(days))))
    scores = avg[draws].mean(axis=1)
    return {
        "gain": float(avg.mean()),
        "adjusted_lower": float(np.quantile(scores, ALPHA / 3, method="lower")),
        "gain_per_date": dict(zip(days, avg.tolist(), strict=True)),
        "draws": len(draws),
    }


def analyze(stage, source):
    verify(stage, source)
    scores = json.loads((stage / "scores.json").read_text())["comparison"]
    out = {}
    for site in ("berlin", "munich"):
        q = pd.read_csv(stage / "receiving" / (site + ".csv"), dtype={"date": str})
        obs = pd.read_csv(stage / "receiving" / (site + "_held.csv"))
        q = q.merge(obs[["group_id", "count36"]], on="group_id", validate="one_to_one")
        with np.load(stage / (site + "_forecasts.npz")) as bank:
            q = q.set_index("group_id").loc[bank["ids"].tolist()].reset_index()
            names = bank["names"].tolist()
            base = names.index(NOMINEE)
            for panel in (
                ["berlin"] if site == "berlin" else ["munich_DMSO", "munich_untreated"]
            ):
                use = q.count36.notna()
                if site == "munich":
                    use &= q.role.eq(panel.split("_")[1])
                current = q.loc[use]
                dates = current.date.to_numpy(str)
                n0, n1 = current.count24.to_numpy(), current.count36.to_numpy()
                log = np.log2((n1 + 1) / (n0 + 1))
                forecasts = bank["counts"][:, use]
                loss = np.abs(bank["values"][:, use] - log)
                other = scores[panel]["log2"]["all_distinct_recipes"]["best_rival"]
                methods = [
                    NOMINEE,
                    other,
                    "historical/f30_count_noise",
                    "standard/hold",
                    "standard/log_recent",
                ]
                event = {}
                for name in dict.fromkeys(methods):
                    yp = forecasts[names.index(name)]
                    event[name] = {}
                    for tag, select in [
                        ("all", np.ones(len(current), bool)),
                        *[(d, dates == d) for d in np.unique(dates)],
                    ]:
                        event[name][tag] = {
                            str(ratio): events(
                                n0[select], n1[select], yp[select], ratio
                            )
                            for ratio in (0.75, 0.5)
                        }
                brackets = {}
                for label, idx in [
                    ("below_10", n0 < 10),
                    ("10_through_99", (n0 >= 10) & (n0 < 100)),
                    ("100_and_above", n0 >= 100),
                ]:
                    brackets[label] = {"groups": int(idx.sum())}
                    if idx.any():
                        brackets[label]["date_mae"] = {
                            n: float(
                                np.mean(
                                    [
                                        loss[names.index(n), idx & (dates == d)].mean()
                                        for d in np.unique(dates[idx])
                                    ]
                                )
                            )
                            for n in methods
                        }
                out[panel] = {
                    "component_gains": {
                        c: component(
                            loss[names.index("ablation/" + c)] - loss[base], dates
                        )
                        for c in ("no_density", "no_pool", "no_count_reliability")
                    },
                    "declines": event,
                    "baseline_size": brackets,
                }
        with np.load(stage / (site + "_forecasts.npz")) as bank:
            q = q.set_index("group_id").loc[bank["ids"].tolist()].reset_index()
            shared = (
                q.line.str.replace("-", "", regex=False).str.upper().eq("MDAMB231")
                & q.count36.notna()
            )
            if site == "munich":
                shared &= q.role.eq("DMSO")
            core = q.loc[shared]
            target = np.log2((core.count36 + 1) / (core.count24 + 1)).to_numpy()
            losses = np.abs(bank["values"][:, shared] - target)
            dates = core.date.to_numpy()
            means = np.mean(
                [losses[:, dates == d].mean(axis=1) for d in np.unique(dates)], axis=0
            )
            method_names = bank["names"].tolist()
            chosen = method_names.index(NOMINEE)
            best = int(np.argmin(means))
            out[site + "_matched_MDA_MB_231"] = {
                "groups": len(core),
                "dates": core.date.value_counts().to_dict(),
                "baseline_count_range": [
                    float(core.count24.min()),
                    float(core.count24.max()),
                ],
                "selected_mae": float(means[chosen]),
                "best": method_names[best],
                "best_mae": float(means[best]),
                "selected_rank": 1 + int((means < means[chosen] - 1e-12).sum()),
                "per_method": dict(zip(method_names, means.tolist(), strict=True)),
            }
    data = source / "Munich/calibration"
    audit = {}
    for h, label in ((24, "early"), (36, "late")):
        path = data / f"remote_{label}_all.jsonl"
        if not path.exists():
            raise ValueError("Both original detector readings are required")
        records = [
            r for r in map(json.loads, path.read_text().splitlines()) if r["hour"] == h
        ]
        target = pd.read_csv(
            stage / "receiving" / ("munich.csv" if h == 24 else "munich_held.csv"),
            dtype={"date": str},
        )
        if len(target) != len(records):
            raise ValueError("Independent algorithm field coverage differs")
        key = {(r["date"], r["field"]): r["counts"] for r in records}
        for method in ("selected", "alternative"):
            delta = np.array(
                [
                    key[(r.date, r.field)][method] - getattr(r, "count" + str(h))
                    for r in target.itertuples()
                ]
            )
            audit[f"{h}_{method}"] = {
                d: {
                    "n": int(i.sum()),
                    "signed_difference": float(delta[i].mean()),
                    "mae": float(np.abs(delta[i]).mean()),
                }
                for d in np.unique(target.date)
                if (i := target.date.eq(d).to_numpy()).any()
            }
    # A true substitute measurement uses the same already issued absolute forecasts and clock-24 lineage.
    rows = pd.read_csv(stage / "receiving/munich.csv", dtype={"date": str})
    cutoff = {
        r["date"] + "_" + r["field"]: r["counts"]
        for r in map(
            json.loads, (data / "remote_late_all.jsonl").read_text().splitlines()
        )
    }
    with np.load(stage / "munich_forecasts.npz") as bank:
        if rows.group_id.tolist() != bank["ids"].tolist():
            raise ValueError("Alternate assay physical order differs")
        for role, subset in rows.groupby("role"):
            prior = subset.count24.to_numpy()
            for measurement in ("selected", "alternative"):
                target = np.array(
                    [
                        cutoff[r.date + "_" + r.field][measurement]
                        for r in subset.itertuples()
                    ]
                )
                truth = np.log2((target + 1) / (prior + 1))
                pred = bank["values"][:, subset.index]
                names = bank["names"].tolist()
                date = subset.date.to_numpy()
                errors = np.abs(pred - truth)
                scores = np.column_stack(
                    [errors[:, date == d].mean(axis=1) for d in np.unique(date)]
                ).mean(axis=1)
                audit[f"forecast_same_inputs_{role}_{measurement}"] = {
                    "mae": dict(zip(names, scores.tolist(), strict=True)),
                    "selected": float(scores[names.index(NOMINEE)]),
                    "best": names[int(np.argmin(scores))],
                }
    out["alternate_count_methods"] = audit
    (stage / "errors.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("source", type=Path)
    p = cli.parse_args()
    analyze(p.stage, p.source)
