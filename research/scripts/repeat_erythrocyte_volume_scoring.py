"""Reselect the most accurate eligible competitor in each paired original-bag resample."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_erythrocyte_storage_scoring import draws, sign_test
from repeat_erythrocyte_volume_source import check_forecast, digest


def compare(truth, forecasts, names, candidate, family=57):
    idx = names.index(candidate)
    matches = np.max(abs(forecasts - forecasts[idx]), axis=1) < 1e-10
    matches[idx] = False
    errors = abs(forecasts - truth).T
    mean = errors.mean(axis=0)
    others = np.arange(len(names)) != idx
    alternatives = {
        "all": np.flatnonzero(others),
        "distinct": np.flatnonzero(others & ~matches),
    }
    if not all(len(x) for x in alternatives.values()):
        raise ValueError("No distinguishable alternative")
    samples = {k: [] for k in alternatives}
    for counts in draws(len(truth)):
        avgs = counts @ errors
        for key, positions in alternatives.items():
            samples[key].append(np.min(avgs[:, positions], axis=1) - avgs[:, idx])
    report = {
        "donors": len(truth),
        "MAE_fL": float(mean[idx]),
        "mean_signed_error_fL": float(np.mean(forecasts[idx] - truth)),
        "rank": int(1 + (mean < mean[idx] - 1e-12).sum()),
        "methods": len(names),
        "other_numerically_identical": np.array(names)[matches].tolist(),
        "ranking": sorted(zip(names, mean.tolist()), key=lambda pair: pair[1]),
    }
    for key, positions in alternatives.items():
        best = positions[np.argmin(mean[positions])]
        gap = errors[:, best] - errors[:, idx]
        boots = np.concatenate(samples[key])
        report[key] = {
            "strongest": names[best],
            "MAE_fL": float(mean[best]),
            "gain": float(gap.mean()),
            "two_sided_95": np.quantile(boots, [0.025, 0.975]).tolist(),
            "search_adjusted_lower": float(
                np.quantile(boots, 0.05 / (family * (family + 1)))
            ),
            "wins": int(np.sum(gap > 1e-12)),
            "ties": int(np.sum(abs(gap) <= 1e-12)),
            "one_sided_sign_p": sign_test(gap),
        }
    return report


def score(source, model, auth):
    issue_path = model / "f57_joint_numeric_seal.json"
    if digest(issue_path) != auth:
        raise ValueError("Wrong F57 seal")
    issue = json.loads(issue_path.read_text())
    for name, val in issue["files"].items():
        if digest(model / name) != val:
            raise ValueError("Changed signed item " + name)
    held = json.loads((source / "held_receipt.json").read_text())
    if held["joint_sha256"] != auth or held["held_sha256"] != digest(
        source / "held.csv"
    ):
        raise ValueError("Wrong F57 source release")
    frame = pd.read_csv(source / "early.csv").merge(
        pd.read_csv(source / "held.csv"),
        how="left",
        on=["id", "site", "unit", "medium", "cohort"],
        validate="one_to_one",
    )
    with np.load(model / issue["forecast"], allow_pickle=False) as z:
        ids = z["ids"].tolist()
        names = z["names"].tolist()
        values = z["values"]
        nom = issue["nominee"]
        check_forecast(z, frame.id.tolist(), nom)
    scenarios = {
        "Krakow": frame.site == "Krakow",
        "Berlin": (frame.site == "Berlin") & (frame.cohort == "documented"),
        "Krakow/prior_layout_excluded": (frame.site == "Krakow")
        & ~frame.id.isin(["Krakow/Men/36", "Krakow/Women/40"]),
        "Berlin/including_unverified_S24": frame.site == "Berlin",
        "Berlin/unverified_S24": frame.cohort == "unverified_S24",
    }
    output = {
        "family": 57,
        "nominee": nom,
        "joint_sha256": auth,
        "physical_sha256": held["held_sha256"],
        "panels": {},
    }
    for site, mask in scenarios.items():
        pos = np.flatnonzero(mask & np.isfinite(frame.mcv3))
        if not len(pos):
            output["panels"][site] = {"eligible": int(mask.sum()), "finite": 0}
            continue
        y = frame.mcv3.to_numpy()[pos]
        pred = values[:, pos]
        row = compare(y, pred, names, nom)
        row["eligible"] = int(mask.sum())
        row["finite"] = len(pos)
        row["ids"] = np.array(ids)[pos].tolist()
        row["missing"] = frame.id.loc[mask & ~np.isfinite(frame.mcv3)].tolist()
        row["mean_observed_change_fL"] = float(np.mean(y - frame.mcv2.to_numpy()[pos]))
        row["observed_change_range_fL"] = (
            (y - frame.mcv2.to_numpy()[pos]).min().item(),
            (y - frame.mcv2.to_numpy()[pos]).max().item(),
        )
        idx = names.index(nom)
        err = abs(pred - y)
        mean = err.mean(axis=1)
        keys = {
            "constant",
            row["all"]["strongest"],
            row["distinct"]["strongest"],
            "extra_trees_3/change",
            *issue["administrative_aliases"].values(),
        }
        for prefix in (
            "Lew_RCM/",
            "tabdpt/",
            "tabicl/",
            "kumo_small/",
            "kumo_medium/",
            "kumo_large/",
            "boosted/",
            "ratio/",
            "empirical_bayes/",
            "raw/",
        ):
            ii = [i for i, n in enumerate(names) if n.startswith(prefix)]
            if ii:
                keys.add(names[min(ii, key=lambda i: mean[i])])
        row["named_gains"] = {}
        for name in sorted(keys):
            k = names.index(name)
            d = err[k] - err[idx]
            b = np.concatenate([w @ d for w in draws(len(d))])
            row["named_gains"][name] = {
                "gain": float(d.mean()),
                "two_sided_95": np.quantile(b, [0.025, 0.975]).tolist(),
                "rank": int(1 + (mean < mean[k] - 1e-12).sum()),
                "MAE_fL": float(mean[k]),
                "per_donor_gap_fL": d.tolist(),
            }
        if site.startswith("Krakow"):
            sd = frame.mcv3_sd.to_numpy()[pos]
            row["mean_within_specimen_SD_fL"] = float(np.nanmean(sd))
            row["reported_SD_n"] = int(np.isfinite(sd).sum())
        output["panels"][site] = row
    (model / "scores.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    print(
        {
            k: (v.get("rank"), v.get("distinct", {}).get("gain"))
            for k, v in output["panels"].items()
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("auth")
    score(**vars(cli.parse_args()))
