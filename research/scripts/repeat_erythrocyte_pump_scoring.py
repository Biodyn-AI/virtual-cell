"""Score independently issued thermal and original two-center forecasts against common official measurements."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_erythrocyte_storage_scoring import draws, sign_test
from repeat_erythrocyte_volume_scoring import compare
from repeat_erythrocyte_volume_source import check_forecast, digest


def score(source, parent, model):
    earlier = parent / "f57_joint_numeric_seal.json"
    extra = model / "f58_joint_numeric_seal.json"
    a = json.loads(earlier.read_text())
    b = json.loads(extra.read_text())
    released = json.loads((source / "held_receipt.json").read_text())
    if released["joint_sha256"] != digest(earlier) or released["held_sha256"] != digest(
        source / "held.csv"
    ):
        raise ValueError("Invalid F57 original physical release")
    if datetime.fromisoformat(b["issued"]) >= datetime.fromisoformat(
        released["released"]
    ):
        raise ValueError("F58 forecasts arrived after common original source release")
    for folder, receipt in ((parent, a), (model, b)):
        if receipt["early_sha256"] != digest(source / "early.csv") or receipt[
            "source_registry_sha256"
        ] != digest(source / "source_registry.json"):
            raise ValueError("Different receiving source")
        for f, checksum in receipt["files"].items():
            if digest(folder / f) != checksum:
                raise ValueError("Different forecast member " + f)
    frame = pd.read_csv(source / "early.csv").merge(
        pd.read_csv(source / "held.csv"),
        how="left",
        on=["id", "site", "unit", "medium", "cohort"],
        validate="one_to_one",
    )
    names = []
    preds = []
    for label, folder, receipt in (("F57", parent, a), ("F58", model, b)):
        with np.load(folder / receipt["forecast"], allow_pickle=False) as z:
            check_forecast(z, frame.id.tolist(), receipt["nominee"])
            names.extend(f"{label}/{n}" for n in z["names"].tolist())
            preds.append(z["values"])
    values = np.concatenate(preds)
    candidate = "F58/" + b["nominee"]
    idx = names.index(candidate)
    cases = {
        "Krakow": frame.site == "Krakow",
        "Berlin": (frame.site == "Berlin") & (frame.cohort == "documented"),
        "Krakow/prior_layout_excluded": (frame.site == "Krakow")
        & ~frame.id.isin(["Krakow/Men/36", "Krakow/Women/40"]),
        "Berlin/including_unverified_S24": frame.site == "Berlin",
        "Berlin/unverified_S24": frame.cohort == "unverified_S24",
    }
    output = {
        "family": 58,
        "family57_joint_sha256": digest(earlier),
        "joint_sha256": digest(extra),
        "physical_sha256": released["held_sha256"],
        "nominee": candidate,
        "panels": {},
    }
    for center, criteria in cases.items():
        sub = np.flatnonzero(criteria & np.isfinite(frame.mcv3))
        if not len(sub):
            output["panels"][center] = {"eligible": int(criteria.sum()), "finite": 0}
            continue
        y = frame.mcv3.to_numpy()[sub]
        p = values[:, sub]
        out = compare(y, p, names, candidate, family=58)
        out["ids"] = frame.id.iloc[sub].tolist()
        out["finite"] = len(sub)
        out["eligible"] = int(criteria.sum())
        errors = np.abs(p - y)
        means = errors.mean(axis=1)
        keys = {
            "F57/" + a["nominee"],
            "F57/constant",
            "F57/raw/damping_1/own_1",
            "F58/Q10/passive_2/active_4/individual_capacity",
            candidate,
            out["all"]["strongest"],
            out["distinct"]["strongest"],
        }
        for active, pas in [(4, 2.5), (2, 2)]:
            keys.add(f"F58/Q10/passive_{pas:g}/active_{active:g}/individual_capacity")
        for prefix in (
            "F58/thermal/transfer_ions/",
            "F58/thermal/no_ions/",
            "F58/thermal/empirical_capacity/",
            "F58/boosted/",
            "F58/tabicl/",
            "F58/tabdpt/",
            "F58/kumo_small/",
            "F58/kumo_medium/",
            "F58/kumo_large/",
        ):
            ii = [j for j, k in enumerate(names) if k.startswith(prefix)]
            if ii:
                keys.add(names[min(ii, key=lambda j: means[j])])
        out["named_gains"] = {}
        for name in sorted(keys):
            j = names.index(name)
            d = errors[j] - errors[idx]
            bootstrap = np.concatenate([count @ d for count in draws(len(d))])
            out["named_gains"][name] = {
                "gain": float(d.mean()),
                "two_sided_95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
                "rank": int(1 + (means < means[j] - 1e-12).sum()),
                "MAE_fL": float(means[j]),
                "exact_one_sided_sign_p": sign_test(d),
                "donor_gains": d.tolist(),
            }
        output["panels"][center] = out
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
    cli.add_argument("parent", type=Path)
    cli.add_argument("model", type=Path)
    score(**vars(cli.parse_args()))
