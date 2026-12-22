"""Reselect the lowest-error alternative inside paired donor resamples."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_erythrocyte_storage_source import TARGETS, check_forecast, digest
from scipy.stats import binomtest


def sign_test(gap):
    gap = np.asarray(gap, dtype=float)
    n = int((abs(gap) > 1e-12).sum())
    return (
        float(binomtest(int((gap > 1e-12).sum()), n, 0.5, alternative="greater").pvalue)
        if n
        else 1.0
    )


def draws(n):
    if n <= 4:
        indices = itertools.product(range(n), repeat=n)
        yield np.array([np.bincount(i, minlength=n) / n for i in indices])
        return
    rng = np.random.default_rng(5151 + n)
    for _ in range(250):
        yield rng.multinomial(n, np.full(n, 1 / n), size=800) / n


def compare(loss, names, candidate, aliases):
    idx = names.index(candidate)
    means = loss.mean(axis=0)
    panels = {
        "all": np.array([i for i in range(len(names)) if i != idx]),
        "distinct": np.flatnonzero(
            ~(np.asarray(aliases) | (np.arange(len(names)) == idx))
        ),
    }
    result = {}
    samples = {k: [] for k in panels}
    for count in draws(len(loss)):
        avg = count @ loss
        for key, other in panels.items():
            samples[key].extend(avg[:, other].min(axis=1) - avg[:, idx])
    for key, other in panels.items():
        best = int(other[np.argmin(means[other])])
        d = loss[:, best] - loss[:, idx]
        r = np.asarray(samples[key])
        result[key] = {
            "best": names[best],
            "field": int(len(other) + 1),
            "rival_score": float(means[best]),
            "point_gain": float(d.mean()),
            "two_sided_95": np.quantile(r, [0.025, 0.975]).tolist(),
            "adaptive_one_sided_lower": float(np.quantile(r, 0.05 / (51 * 52))),
            "rank": int(1 + (means[other] < means[idx] - 1e-12).sum()),
            "tied_at_nominee": int((abs(means[other] - means[idx]) <= 1e-12).sum() + 1),
            "donors_won_vs_point_best": int((d > 1e-12).sum()),
            "sign_p_vs_point_best": sign_test(d),
            "donor_gaps_vs_point_best": d.tolist(),
        }
    return result


def summarize(frame, bank):
    names = bank["names"].tolist()
    candidate = "kinetic_chosen_blended"
    idx = names.index(candidate)
    values = bank["values"]
    truth = frame[["glucose3", "lactate3"]].to_numpy(float)
    scenarios = {
        s: np.flatnonzero(frame.site == s) for s in sorted(frame.site.unique())
    }
    scenarios["Krakow/omit_prior_hematocrit_layout"] = np.flatnonzero(
        (frame.site == "Krakow") & ~frame.id.isin(["Krakow/Men/36", "Krakow/Women/40"])
    )
    reports = {}
    for site, sub in scenarios.items():
        rows = {}
        for label, jj in [("joint", [0, 1]), ("glucose", [0]), ("lactate", [1])]:
            keep = sub[np.isfinite(truth[sub][:, jj]).all(axis=1)]
            pred = values[:, keep][:, :, jj]
            y = truth[keep][:, jj]
            error = abs(pred - y[None, :, :]).mean(axis=2).T
            alias = np.max(abs(pred - pred[[idx]]), axis=(1, 2)) < 1e-10
            alias[idx] = False
            row = compare(error, names, candidate, alias)
            means = error.mean(axis=0)
            row.update(
                donors=frame.id.iloc[keep].tolist(),
                eligible=len(sub),
                finite=len(keep),
                nominee_MAE=float(means[idx]),
                aliases=[n for n, a in zip(names, alias) if a],
                ranking=sorted(zip(names, means.tolist()), key=lambda x: x[1]),
                missing=frame.id.iloc[np.setdiff1d(sub, keep)].tolist(),
            )
            keys = {
                row["all"]["best"],
                row["distinct"]["best"],
                "empirical_chosen",
                "kinetic_chosen",
                "without_coupling_blended",
                "without_partition_blended",
                "damped/g1/l1",
                "damped/g0/l0",
            }
            for pref in (
                "native/Holzhuetter/",
                "native/Mulquiney/",
                "tabicl/",
                "tabdpt/",
                "kumo_small/",
                "kumo_medium/",
                "kumo_large/",
                "boosted/",
            ):
                choices = [i for i, n in enumerate(names) if n.startswith(pref)]
                if choices:
                    keys.add(names[min(choices, key=lambda i: means[i])])
            row["named"] = {}
            for n in sorted(keys):
                k = names.index(n)
                d = error[:, k] - error[:, idx]
                bootstrap = np.concatenate([w @ d for w in draws(len(d))])
                row["named"][n] = {
                    "gain": float(d.mean()),
                    "two_sided_95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                    "donor_sign_test": sign_test(d),
                    "per_donor": d.tolist(),
                }
            rows[label] = row
        reports[site] = rows
    return reports


def score(source, folder, auth):
    reg = folder / "f51_joint_numeric_seal.json"
    if digest(reg) != auth:
        raise ValueError("Different numerical issue")
    issue = json.loads(reg.read_text())
    for name, val in issue["files"].items():
        if digest(folder / name) != val:
            raise ValueError("Changed signed file " + name)
    held = json.loads((source / "held_receipt.json").read_text())
    if held["joint_sha256"] != auth or held["held_sha256"] != digest(
        source / "held.csv"
    ):
        raise ValueError("Physical release mismatch")
    frame = pd.read_csv(source / "early.csv").merge(
        pd.read_csv(source / "held.csv"),
        on=["id", "site", "unit", "sex"],
        validate="one_to_one",
        how="left",
    )
    with np.load(folder / issue["forecast"], allow_pickle=False) as bank:
        check_forecast(bank, frame.id.tolist(), issue["nominee"])
        result = {
            "family": 51,
            "nominee": issue["nominee"],
            "targets": TARGETS,
            "forecast_sha256": digest(folder / issue["forecast"]),
            "seal_sha256": auth,
            "held_sha256": held["held_sha256"],
            "panels": summarize(frame, bank),
        }
    (folder / "scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        {
            s: (p["joint"]["nominee_MAE"], p["joint"]["distinct"]["point_gain"])
            for s, p in result["panels"].items()
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("auth")
    score(**vars(cli.parse_args()))
