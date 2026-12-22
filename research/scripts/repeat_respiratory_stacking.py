"""Fit one calibration-dependent stacking rule on physically disjoint prior acquisition dates."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from repeat_dry_mass_score import immutable
from repeat_fibroblast_respiration_data import sha, verify_joint
from repeat_fibroblast_respiration_model import SITES, well_weights
from repeat_fibroblast_respiration_score import COMPONENTS, comparison, inputs
import pandas as pd

GRID = (
    np.array([(i, j, 20 - i - j) for i in range(21) for j in range(21 - i)], float) / 20
)
STRENGTHS = np.array([0, 0.001, 0.003, 0.01, 0.03, 0.10, 0.30])
NOMINEE = "virtual_cell/calibration_adaptive_respiration"
ALPHA = 0.05 / (34 * 35)


def select(loss, anchor, strength):
    distance = np.sum((GRID - anchor) ** 2, axis=1)
    risk = loss + strength * distance
    tied = np.flatnonzero(risk <= risk.min() + 1e-14)
    return GRID[tied[np.argmin(distance[tied])]]


def anchor(risks):
    return GRID[
        np.argmin(np.maximum(*risks) + 0.002 * np.sum((GRID - 1 / 3) ** 2, axis=1))
    ]


def read(primary, site):
    frame = inputs(primary, site)
    paths = []
    feature = primary / "models" / (site + "_features.npz")
    paths.append(feature)
    with np.load(feature) as z:
        tr, te = z["train"], z["test"]
        y = z["y"][tr]
        ids = z["ids"][te]
        cal = z["ids"][tr]
        if np.isfinite(z["y"][te]).any():
            raise ValueError("Held observations present")
    train = []
    test = []
    for component in COMPONENTS:
        task, key = component.split("/", 1)
        p = primary / "models" / (site + "_" + task + ".npz")
        paths.append(p)
        with np.load(p) as z:
            if not np.array_equal(cal, z["train_ids"]) or not np.array_equal(
                ids, z["ids"]
            ):
                raise ValueError("Changed receiving wells")
            names = z["oof_names"].tolist()
            train.append(z["oof"][:, names.index(key)])
            test.append(z["values"][:, z["names"].tolist().index(key)])
            if task == "classical":
                ref = z["oof"][:, names.index("native/fraction/individual")]
    obs = np.column_stack(train)
    trial = np.column_stack(test)
    frame = frame[tr].reset_index(drop=True)
    bydate = []
    normalizer = []
    for _, idx in frame.groupby("date", sort=True).indices.items():
        w = well_weights(frame.iloc[idx])
        bydate.append(w @ abs(obs[idx] @ GRID.T - y[idx, None]))
        normalizer.append(float(w @ abs(ref[idx] - y[idx])))
    return ids, trial, np.array(bydate), np.array(normalizer), paths


def fit_rule(fields):
    units = GRID.max(1) == 1
    risks = [v[2].mean(0) / v[3].mean() for v in fields]
    current = anchor(risks)
    dev = []
    for s, (_, _, days, ref, _) in enumerate(fields):
        scores = np.empty((len(days), len(STRENGTHS)))
        for j in range(len(days)):
            included = np.arange(len(days)) != j
            rest = days[included].mean(0) / ref[included].mean()
            pair = risks.copy()
            pair[s] = rest
            hold_anchor = anchor(pair)
            for k, penalty in enumerate(STRENGTHS):
                candidate = select(rest, hold_anchor, penalty)
                scores[j, k] = days[
                    j, np.flatnonzero(np.all(GRID == candidate, axis=1))[0]
                ]
        dev.append(scores.mean(0) / days.mean(0)[units].min())
    worst = np.max(dev, axis=0)
    strength = float(STRENGTHS[np.flatnonzero(worst <= worst.min() + 1e-14)[-1]])
    relative = [v / v[units].min() - 1 for v in risks]
    pooled = select(np.maximum(*relative), np.ones(3) / 3, 0)
    weights = []
    for s, loss in enumerate(risks):
        local = select(loss, current, 0)
        nom = select(loss, current, strength)
        ablated = nom.copy()
        ablated[0] = 0
        if not ablated.sum():
            ablated = np.array([0.0, 0.5, 0.5])
        ablated /= ablated.sum()
        d = {
            NOMINEE: nom,
            "stacking/local_unpenalized": local,
            "stacking/pooled_minimax_regret": pooled,
            "stacking/other_lab": select(risks[1 - s], np.ones(3) / 3, 0),
            "stacking/half_pooling": (local + current) / 2,
            "stacking/best_historical_component": GRID[units][np.argmin(loss[units])],
            "stacking/uniform": np.ones(3) / 3,
            "stacking/without_physiology": ablated,
        }
        weights.append(d)
    return current, strength, dev, weights


def issue(root, primary):
    receipt = root / "numeric_receipt.json"
    if receipt.exists():
        return sha(receipt)
    possibles = [
        primary / "joint_seal.json",
        *[primary / site / "held.csv" for site in SITES],
    ]
    before = any(p.exists() for p in possibles)
    panels = [read(primary, s) for s in SITES]
    common, penalty, dev, chosen = fit_rule(panels)
    previous = json.loads((primary / "prospective_nominee_identity.json").read_text())
    np.testing.assert_array_equal(common, previous["shared_weights"])
    output = {}
    for site, (ids, values, _, _, paths), coeff in zip(
        SITES, panels, chosen, strict=True
    ):
        names = sorted(coeff)
        forecast = np.column_stack([values @ coeff[n] for n in names])
        if not np.isfinite(forecast).all():
            raise ValueError("Nonfinite issued external prediction")
        bank = root / (site + "_forecasts.npz")
        np.savez_compressed(bank, ids=ids, names=np.array(names), values=forecast)
        got = forecast[:, names.index(NOMINEE)]
        output[site] = {
            "bank_sha256": sha(bank),
            "weights": {k: v.tolist() for k, v in coeff.items()},
            "identical_new_rivals": [
                k
                for k in names
                if k != NOMINEE
                and np.allclose(got, forecast[:, names.index(k)], atol=1e-12, rtol=0)
            ],
            "component_files": {str(p.relative_to(primary)): sha(p) for p in paths},
            "wells": len(ids),
        }
    after = any(p.exists() for p in possibles)
    immutable(
        receipt,
        {
            "family": 34,
            "family_alpha": ALPHA,
            "prospective": not (before or after),
            "original_nominee_receipt_sha256": sha(
                primary / "prospective_nominee_identity.json"
            ),
            "code_sha256": sha(Path(__file__)),
            "protocol_sha256": sha(root / "registered_plan.md"),
            "selection_details_sha256": sha(root / "selection_details.md"),
            "original_shared_anchor": common.tolist(),
            "strengths": STRENGTHS.tolist(),
            "selected_strength": penalty,
            "development_loss_ratios": [v.tolist() for v in dev],
            "sites": output,
        },
    )
    return sha(receipt)


def score(root, primary):
    joint = verify_joint(primary)
    rec = json.loads((root / "numeric_receipt.json").read_text())
    original = json.loads((primary / "joint_seal.json").read_text())
    result = {}
    if rec["original_nominee_receipt_sha256"] != sha(
        primary / "prospective_nominee_identity.json"
    ):
        raise ValueError("Original calibration changed")
    for s, site in enumerate(SITES):
        folder = primary / site
        truth_record = json.loads((folder / "truth.json").read_text())
        if truth_record["joint_sha256"] != joint or truth_record["held_sha256"] != sha(
            folder / "held.csv"
        ):
            raise ValueError("Physical response changed")
        fresh = root / (site + "_forecasts.npz")
        if sha(fresh) != rec["sites"][site]["bank_sha256"]:
            raise ValueError("Adaptive field changed")
        f = inputs(primary, site)
        f = f[f.role.eq("held")].reset_index(drop=True)
        measured = pd.read_csv(
            folder / "held.csv", float_precision="round_trip"
        ).set_index("well_id")
        if measured.index.duplicated().any() or set(measured.index) != set(f.well_id):
            raise ValueError("Changed physical roster")
        y = measured.response.reindex(f.well_id).to_numpy()
        ok = np.isfinite(y)
        with (
            np.load(primary / original["forecast_banks_sha256"][site][0]) as prev,
            np.load(fresh) as new,
        ):
            if not np.array_equal(prev["ids"], new["ids"]) or not np.array_equal(
                f.well_id, new["ids"]
            ):
                raise ValueError("Unmatched physical wells")
            names = [*prev["names"].tolist(), *new["names"].tolist()]
            values = np.column_stack([prev["values"], new["values"]])
        point, _, _ = comparison(
            f[ok], y[ok], values[ok], names, NOMINEE, 34091 + s, draws=6000, alpha=ALPHA
        )
        if point["point_margin"] > 0:
            point, _, _ = comparison(
                f[ok],
                y[ok],
                values[ok],
                names,
                NOMINEE,
                34091 + s,
                draws=100000,
                alpha=ALPHA,
            )
        point["identical_forecasts"] = [
            n
            for i, n in enumerate(names)
            if n != NOMINEE
            and np.allclose(
                values[:, i], values[:, names.index(NOMINEE)], rtol=0, atol=1e-12
            )
        ]
        result[site] = point
    immutable(
        root / "scores.json",
        {
            "original_joint_sha256": joint,
            "new_receipt_sha256": sha(root / "numeric_receipt.json"),
            "prospective": rec["prospective"],
            "sites": result,
        },
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("primary", type=Path)
    p.add_argument("stage", choices=("seal", "score"))
    a = p.parse_args()
    print(
        (
            issue(a.root, a.primary)
            if a.stage == "seal"
            else {s: v["point_margin"] for s, v in score(a.root, a.primary).items()}
        ),
        flush=True,
    )
