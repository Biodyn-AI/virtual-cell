"""Seal all numeric forecasts, then score archived and fresh dose tests on identical rows."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_drug_data import digest, write_json
from repeat_drug_review import interval
from repeat_drug_tabicl_data import PANELS, authorized_measurements

NOMINATED = "tabicl_hill_median"
HALF = "half_tabicl_hill_robust"


def assemble(root, panel):
    out = root / "tabicl" / panel
    original = root / panel
    masks = json.loads((out / "inputs.sha256.json").read_text())
    if any(digest(out / k) != h for k, h in masks.items()):
        raise ValueError("Masked design changed")
    if (
        digest(original / "forecasts.npz")
        != json.loads((original / "seal.json").read_text())["forecasts.npz"]
    ):
        raise ValueError("Archived numerical forecasts changed")
    with np.load(out / "queries.npz") as z:
        query = dict(z)
    old = query["historical"]
    with (
        np.load(original / "forecasts.npz") as a,
        np.load(out / "controls.npz") as b,
        np.load(out / "tabicl.npz") as t,
    ):
        names = a["names"].tolist()
        if names != b["names"].tolist() or len(names) != 48:
            raise ValueError("Original control bank missing")
        for k, r in [("sites", "site"), ("families", "family"), ("drugs", "drug")]:
            if not np.array_equal(a[k], query[r][old]) or not np.array_equal(
                b[k], query[r][~old]
            ):
                raise ValueError("Control identity order mismatch")
        conventional = np.concatenate([a["values"], b["values"]], axis=1).astype("f8")
        tab = t["names"].tolist()
        if tab != [
            f"tabicl_{p}_{q}"
            for p in ("direct", "linear", "hill")
            for q in ("mean", "median")
        ]:
            raise ValueError("Incomplete foundation model bank")
        values = np.concatenate([conventional, t["values"]], axis=0)
        names.extend(tab)
    values = np.vstack(
        [
            values,
            (values[names.index("robust_stack")] + values[names.index(NOMINATED)]) / 2,
        ]
    )
    names.append(HALF)
    if values.shape != (55, len(old)) or not np.isfinite(values).all():
        raise ValueError("Nonfinite forecasts or incomplete rows")
    return query, names, values


def freeze(root):
    out = root / "tabicl"
    manifest = {}
    for panel in PANELS:
        dest = out / panel
        query, names, values = assemble(root, panel)
        np.savez_compressed(dest / "combined.npz", names=names, values=values, **query)
        for key in (
            "combined.npz",
            "tabicl.npz",
            "controls.npz",
            "queries.npz",
            "reserve_roster.json",
            "inputs.npz",
            "inputs.sha256.json",
            "controls/historical_replay.json",
        ):
            manifest[panel + "/" + key] = digest(dest / key)
    for key in ("roster_seal.json", "frozen_plan.md"):
        manifest[key] = digest(out / key)
    write_json(out / "full_forecast_seal.json", manifest)


def assess(names, values, y, families, drugs, candidate=NOMINATED, original_names=None):
    if not len(y) or values.shape != (len(names), len(y)):
        raise ValueError("Unmatched evaluation panel")
    fs, fi = np.unique(families, return_inverse=True)
    cs, ci = np.unique(drugs, return_inverse=True)
    loss = np.abs(values - y)
    unit = np.column_stack([loss[:, fi == j].mean(1) for j in range(len(fs))])
    avg = unit.mean(1)
    sampled = np.random.default_rng(942216)
    fm = sampled.multinomial(len(fs), np.full(len(fs), 1 / len(fs)), size=4000)
    cw = sampled.multinomial(len(cs), np.full(len(cs), 1 / len(cs)), size=4000)
    # Each nonempty family keeps one unit of weight after its drugs are sampled.
    two = np.zeros((len(names), 4000))
    total = np.zeros(4000)
    for j in range(len(fs)):
        rows = fi == j
        w = cw[:, ci[rows]]
        den = w.sum(1)
        two += ((loss[:, rows] @ w.T) / np.maximum(den, 1)) * fm[:, j]
        total += fm[:, j] * (den > 0)
    fboot = unit @ fm.T / len(fs)
    valid = total > 0
    both = two[:, valid] / total[valid]
    active = names.index(candidate)
    if original_names is None:
        original_names = [k for k in names if not k.startswith("tabicl_") and k != HALF]

    def band(rivals, reference=active):
        rival = min(rivals, key=lambda i: avg[i])
        family_gain = fboot[rivals].min(0) - fboot[reference]
        crossed_gain = both[rivals].min(0) - both[reference]
        return {
            "best": names[rival],
            "gain": float(avg[rival] - avg[reference]),
            "family_ci": interval(family_gain),
            "family_drug_ci": interval(crossed_gain),
            "family_ci_97.5pct": np.quantile(family_gain, [0.0125, 0.9875]).tolist(),
            "family_drug_ci_97.5pct": np.quantile(
                crossed_gain, [0.0125, 0.9875]
            ).tolist(),
        }

    leader = int(np.argmin(avg))
    return {
        "scored": len(y),
        "families": len(fs),
        "compounds": len(cs),
        "valid_family_drug_draws": int(valid.sum()),
        "mae": dict(zip(names, avg.tolist())),
        "observed_leader": names[leader],
        "exploratory_leader_vs_remaining": band(
            [i for i in range(len(names)) if i != leader], reference=leader
        ),
        "expanded": band([i for i in range(len(names)) if i != active]),
        "original": band([names.index(k) for k in original_names]),
        "versus_robust": band([names.index("robust_stack")]),
        "versus_direct_median": band([names.index("tabicl_direct_median")]),
    }


def score(root):
    out = root / "tabicl"
    additional = out / "transfer"
    if (additional / "frozen_plan.md").exists():
        lock = json.loads((additional / "seal.json").read_text())
        if digest(additional / "forecasts.npz") != lock["forecasts"]:
            raise ValueError(
                "Additional registered numeric forecasts must be frozen first"
            )
    boosts = out / "boosting"
    if (boosts / "frozen_plan.md").exists():
        lock = json.loads((boosts / "seal.json").read_text())
        if any(digest(boosts / file) != expected for file, expected in lock.items()):
            raise ValueError("Registered tree challenger forecasts changed")
    if (boosts / "calibration_plan.md").exists():
        lock = json.loads((boosts / "calibration_seal.json").read_text())
        if any(digest(boosts / file) != expected for file, expected in lock.items()):
            raise ValueError("Calibrated tree challenger forecasts changed")
    manifest = json.loads((out / "full_forecast_seal.json").read_text())
    source = json.loads((out / "roster_seal.json").read_text())["source"]
    if any(digest(out / key) != h for key, h in manifest.items()) or any(
        digest(root / key) != h for key, h in source.items()
    ):
        raise ValueError("Release seal changed")
    panels = {}
    pools = {}
    prior_area = set()
    for folder in (root, root / "reserve"):
        for file in folder.glob("*_inputs.npz"):
            with np.load(file) as h:
                prior_area.update(h["families"])
                prior_area.update(h.get("ref_families", []))
    for panel in PANELS:
        stage = out / panel
        rc = json.loads((stage / "reserve_roster.json").read_text())
        with np.load(stage / "combined.npz") as z:
            pred = dict(z)
        with np.load(root / panel / "held.npz") as h:
            old = pred["historical"]
            for k, raw in [
                ("sites", "site"),
                ("families", "family"),
                ("drugs", "drug"),
            ]:
                if not np.array_equal(h[k], pred[raw][old]):
                    raise ValueError("Archived outcome roster mismatch")
            previous = h["actual"]
        # Never gather fresh targets until all three release bundles have been verified.
        observed = {}
        for site in np.unique(pred["site"]):
            allowed = {
                (row["family"], row["drug"], row["center"])
                for row in rc
                if row["site"] == site
            }
            vals = authorized_measurements(
                root / panel / f"{site}_measured.csv.gz", allowed
            )
            observed.update({(site, *key): v for key, v in vals.items()})
        for field in ("site", "family", "drug"):
            if not np.array_equal([row[field] for row in rc], pred[field][~old]):
                raise ValueError("New outcome roster mismatch")
        y = np.r_[
            previous,
            [observed[r["site"], r["family"], r["drug"], r["center"]] for r in rc],
        ]
        names = pred["names"].tolist()
        np.savez_compressed(
            stage / "scored_truth.npz",
            actual=y,
            site=pred["site"],
            family=pred["family"],
            drug=pred["drug"],
            historical=old,
        )
        archive = json.loads((root / panel / "scores.json").read_text())
        for site in np.unique(pred["site"]):
            site_rows = pred["site"] == site
            panels.setdefault(panel, {})[site] = {}
            for label, use in [
                ("historical", old),
                ("new", ~old),
                ("strict", pred["strictly_new"]),
            ]:
                mask = site_rows & use
                pack = (
                    pred["values"][:, mask],
                    y[mask],
                    pred["family"][mask],
                    pred["drug"][mask],
                )
                stats = assess(names, *pack)
                if label == "historical":
                    np.testing.assert_allclose(
                        [stats["mae"][k] for k in archive[site]["mae"]],
                        list(archive[site]["mae"].values()),
                        rtol=3e-7,
                        atol=2e-8,
                    )
                stats["families_in_earlier_whole_curve_data"] = len(
                    set(pack[2]) & prior_area
                )
                panels[panel][site][label] = stats
                pools.setdefault((site, label), []).append(pack)
    joined = {}
    for (site, label), packs in pools.items():
        values = np.concatenate([p[0] for p in packs], axis=1)
        y, f, d = [np.concatenate([p[i] for p in packs]) for i in (1, 2, 3)]
        if len(set(zip(f, d))) != len(f):
            raise ValueError("Repeated dose outcome in pooled study")
        item = assess(names, values, y, f, d)
        item["families_in_earlier_whole_curve_data"] = len(set(f) & prior_area)
        joined.setdefault(site, {})[label] = item
    write_json(
        out / "scores.json",
        {"nominated": NOMINATED, "panel_scores": panels, "study_scores": joined},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "score"])
    p.add_argument("root", type=Path)
    a = p.parse_args()
    (freeze if a.stage == "freeze" else score)(a.root)
