"""Release both respiratory forecast fields together, then score paired physical wells."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_dry_mass_score import immutable
from repeat_fibroblast_respiration_data import sha, verify_joint
from repeat_fibroblast_respiration_domain import replicate_reference
from repeat_fibroblast_respiration_fit import TASKS
from repeat_fibroblast_respiration_model import (
    SITES,
    context_label,
    weights,
    well_weights,
)

NOMINEE = "virtual_cell/conditional_respiratory_response"
COMPONENTS = (
    "classical/native/kinetic/donor_condition",
    "tabicl/full/sample/direct/median/well_adjusted",
    "kumo_large/full/well/direct/median",
)
ALPHA = 0.05 / (29 * 30)


def inputs(root, site):
    return pd.read_csv(
        root / site / "early.csv",
        dtype={"date": str, "donor": str},
        keep_default_na=False,
        float_precision="round_trip",
    )


def read_bank(root, site, *, calibration=True):
    base = root / "models"
    f = inputs(root, site)
    with np.load(base / (site + "_features.npz")) as z:
        tr, te = z["train"], z["test"]
        y = z["y"][tr]
        train_ids = z["ids"][tr]
        ids = z["ids"][te]
        if not np.array_equal(f.well_id, z["ids"]) or np.isfinite(z["y"][te]).any():
            raise ValueError("Invalid source roster or exposed held well")
    pred = {}
    oof = {}
    for task in (*TASKS, "domain"):
        with np.load(base / (site + "_" + task + ".npz")) as z:
            if not np.array_equal(z["ids"], ids):
                raise ValueError(f"{site}/{task}: different physical wells")
            pred.update(
                {
                    task + "/" + name: v
                    for name, v in zip(z["names"], z["values"].T, strict=True)
                }
            )
            if "oof_names" in z:
                if not np.array_equal(z["train_ids"], train_ids):
                    raise ValueError("Different chronological calibration wells")
                oof.update(
                    {
                        task + "/" + name: v
                        for name, v in zip(z["oof_names"], z["oof"].T, strict=True)
                    }
                )
    if not calibration:
        return ids, pred, None
    w = well_weights(f[tr])
    o = np.column_stack([oof[k] for k in COMPONENTS])
    ref = float(w @ np.abs(oof["classical/native/fraction/individual"] - y))
    return ids, pred, (o, y, w, ref)


def frozen_predictions(pred, mixture):
    basis = np.column_stack([pred[k] for k in COMPONENTS])
    pred[NOMINEE] = basis @ mixture
    pred["ablation/equal_three"] = basis.mean(1)
    pred["ablation/public_pair"] = basis[:, 1:].mean(1)
    for label, native, public in [
        (
            "no_within_well",
            "classical/native/kinetic/group",
            "tabicl/full/sample/direct/median/group_only",
        ),
        (
            "raw_within_well",
            "classical/native/kinetic/no_shrinkage",
            "tabicl/full/sample/direct/median/raw_adjusted",
        ),
        ("all_well_models", COMPONENTS[0], "tabicl/full/well/direct/median"),
        (
            "no_donor",
            "classical/native/kinetic/no_identity",
            "tabicl/no_identity/sample/direct/median/well_adjusted",
        ),
    ]:
        last = (
            "kumo_large/no_identity/well/direct/median"
            if label == "no_donor"
            else COMPONENTS[2]
        )
        pred["ablation/" + label] = (
            np.column_stack([pred[native], pred[public], pred[last]]) @ mixture
        )
    names = sorted(pred)
    matrix = np.column_stack([pred[n] for n in names])
    if not np.isfinite(matrix).all():
        raise ValueError("Incomplete frozen field")
    return names, matrix


def issue(root):
    if (root / "joint_seal.json").exists():
        return verify_joint(root)
    prepared = {s: read_bank(root, s) for s in SITES}
    mixture = weights([prepared[s][2] for s in SITES])
    registry = {}
    banks = {}
    calibration = {}
    provenance = json.loads((root / "model_provenance.json").read_text())
    for name, h in provenance["local_files"].items():
        if sha(root / name) != h:
            raise ValueError("Changed source or script before release: " + name)
    for site, (ids, pred, (o, y, w, ref)) in prepared.items():
        registry[site] = sha(root / site / "source_registry.json")
        names, matrix = frozen_predictions(pred, mixture)
        file = site + "/issued_forecasts.npz"
        np.savez_compressed(root / file, ids=ids, names=np.array(names), values=matrix)
        banks[site] = [file, sha(root / file)]
        calibration[site] = {
            "component_mae": (w @ abs(o - y[:, None])).tolist(),
            "mixture_mae": float(w @ abs(o @ mixture - y)),
            "fraction_mae": ref,
        }
    immutable(
        root / "joint_seal.json",
        {
            "family": 29,
            "nominee": NOMINEE,
            "components": COMPONENTS,
            "single_weight_vector": mixture.tolist(),
            "chronological_calibration": calibration,
            "family_alpha": ALPHA,
            "forecast_banks_sha256": banks,
            "source_registry_sha256": registry,
            "provenance_sha256": sha(root / "model_provenance.json"),
        },
    )
    return verify_joint(root)


def comparison(
    frame, truth, forecasts, names, candidate, seed, draws=6000, *, alpha=ALPHA
):
    error = np.abs(forecasts - np.asarray(truth)[:, None])
    # Average wells within each physical plate, then plates within a donor/date.
    table = pd.DataFrame(error)
    for col in ("date", "donor", "plate"):
        table[col] = frame[col].to_numpy()
    cells = (
        table.groupby(["date", "donor", "plate"], sort=True)
        .mean()
        .groupby(["date", "donor"])
        .mean()
    )
    dates = cells.groupby("date").mean()
    donors = cells.groupby("donor").mean()
    ndate, ndonor = len(dates), len(donors)
    di = dates.index.get_indexer(cells.index.get_level_values("date"))
    gi = donors.index.get_indexer(cells.index.get_level_values("donor"))
    value = cells.to_numpy()
    point = dates.mean().to_numpy()
    idx = names.index(candidate)
    rivals = np.flatnonzero(np.arange(len(names)) != idx)
    best = int(rivals[np.argmin(point[rivals])])
    report = {
        "nominee": candidate,
        "methods": len(names),
        "mae": dict(zip(names, point.tolist(), strict=True)),
        "strongest_rival": names[best],
        "point_margin": float(point[best] - point[idx]),
        "rank": 1 + int(np.sum(point < point[idx] - 1e-12)),
        "enrolled_measured_wells": len(frame),
        "dates": ndate,
        "donors": ndonor,
        "plates": int(frame.plate.nunique()),
        "uncertainty": {},
    }
    if not draws:
        return report, dates, donors
    rng = np.random.default_rng(seed)
    for scheme in ("dates", "crossed_dates_donors"):
        # Resample dates and donor identities, reusing a donor's multiplicity on every
        # date where that donor appeared. Normalize within each surviving date.
        samples = np.empty((draws, len(rivals)), dtype=np.float64)
        filled = 0
        while filled < draws:
            n = min(128, draws - filled)
            day = rng.multinomial(ndate, np.full(ndate, 1 / ndate), size=n).astype(
                float
            )
            if scheme == "dates":
                losses = (day / ndate) @ dates.to_numpy()
            else:
                donor = rng.multinomial(
                    ndonor, np.full(ndonor, 1 / ndonor), size=n
                ).astype(float)
                mult = donor[:, gi]
                den = np.zeros((n, ndate))
                # Sparse date/donor panels need a separate normalization for each date.
                for j in range(len(di)):
                    den[:, di[j]] += mult[:, j]
                day *= den > 0
                keep = day.sum(1) > 0
                if not keep.any():
                    continue
                day = day[keep]
                mult = mult[keep]
                den = den[keep]
                cell_weight = (
                    day[:, di]
                    / day.sum(1)[:, None]
                    * mult
                    / np.maximum(den[:, di], 1.0)
                )
                losses = cell_weight @ value
            delta = losses[:, rivals] - losses[:, idx, None]
            samples[filled : filled + len(delta)] = delta
            filled += len(delta)
        worst = samples.min(1)
        lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
        report["uncertainty"][scheme] = {
            "draws": draws,
            "family_alpha": alpha,
            "margin_q025": float(np.quantile(worst, 0.025)),
            "margin_q975": float(np.quantile(worst, 0.975)),
            "margin_family_lower": float(np.quantile(worst, alpha)),
            "probability_strict_win": float(np.mean(worst > 1e-12)),
            "paired": {
                names[j]: {
                    "difference": float(point[j] - point[idx]),
                    "q025": float(lo[k]),
                    "q975": float(hi[k]),
                    "probability_margin_positive": float(
                        np.mean(samples[:, k] > 1e-12)
                    ),
                }
                for k, j in enumerate(rivals)
            },
        }
    return report, dates, donors


def score(root, draws=6000):
    token = verify_joint(root)
    seal = json.loads((root / "joint_seal.json").read_text())
    if sha(root / "model_provenance.json") != seal["provenance_sha256"]:
        raise ValueError("Different underlying domain and comparator manifest")
    out = {"joint_sha256": token, "metric": "pmol O2/min/well MAE", "sites": {}}
    for i, site in enumerate(SITES):
        folder = root / site
        stamp = json.loads((folder / "truth.json").read_text())
        if stamp["joint_sha256"] != token or stamp["held_sha256"] != sha(
            folder / "held.csv"
        ):
            raise ValueError("Physical response release differs")
        roster = inputs(root, site)
        cal = roster[roster.role.eq("calibration")]
        f = roster[roster.role.eq("held")].reset_index(drop=True)
        measured = pd.read_csv(
            folder / "held.csv", float_precision="round_trip"
        ).set_index("well_id")
        if not measured.index.is_unique or set(f.well_id) != set(measured.index):
            raise ValueError("Physical truth changed the enrolled query panel")
        outcome = measured.response.reindex(f.well_id).to_numpy()
        with np.load(root / seal["forecast_banks_sha256"][site][0]) as z:
            if not np.array_equal(f.well_id, z["ids"]):
                raise ValueError("Numeric query changed")
            names = z["names"].tolist()
            forecasts = z["values"]
        observed = np.isfinite(outcome)
        ctx = f.condition.map(context_label)
        controls = f.condition.str.contains(
            r"(?i)ctrl|control|untreated|vehicle", regex=True
        )
        prior = f.donor.isin(cal.donor)
        parts = {
            "all": np.ones(len(f), bool),
            "registered_control": controls.to_numpy(),
            "known_donor": prior.to_numpy(),
            "new_donor": ~prior.to_numpy(),
        }
        parts.update({"condition/" + k: ctx.eq(k).to_numpy() for k in sorted(set(ctx))})
        if site == "Columbia":
            original_ports = json.loads(
                (folder / "injection_metadata.json").read_text()
            )
            evidence = []
            for row in f.itertuples():
                originals = original_ports[row.plate]
                culture = {
                    v["ReagentName"]
                    for s in originals
                    for v in s["groups"].get(row.culture, [])
                }
                plate = {
                    v["ReagentName"] for s in originals for v in s["plate_strategy"]
                }
                if (culture | plate) - {"Oligomycin"}:
                    raise ValueError("A different port reagent was recorded")
                evidence.append(
                    "culture_port"
                    if culture
                    else (
                        "plate_port"
                        if plate
                        else "native_named_stage" if originals else "wave_named_stage"
                    )
                )
            evidence = np.asarray(evidence)
            parts.update(
                {"port_evidence/" + k: evidence == k for k in sorted(set(evidence))}
            )
        if site == "Columbia" and (folder / "native_wave_early_review.json").is_file():
            marker = json.loads((folder / "native_wave_early_review.json").read_text())[
                "native_early"
            ]
            agreement = f.plate.map(lambda plate: marker[plate]["class"])
            parts.update(
                {
                    "native_wave_agreement/" + k: agreement.eq(k).to_numpy()
                    for k in sorted(set(agreement))
                }
            )
        report = {
            "issued": len(f),
            "complete_physical_responses": int(observed.sum()),
            "missing_by_date": f[~observed].date.value_counts().to_dict(),
            "panels": {},
        }
        reference = replicate_reference(f, outcome)
        valid = observed & np.isfinite(reference)
        if valid.any():
            w = well_weights(f[valid])
            report["experimental_reference"] = {
                "matched_wells": int(valid.sum()),
                "paired_well_mae": float(w @ abs(reference[valid] - outcome[valid])),
                "nominee_on_identical_wells": float(
                    w @ abs(forecasts[valid, names.index(NOMINEE)] - outcome[valid])
                ),
            }
        basal = f[["basal0", "basal1", "basal2"]].median(axis=1).to_numpy()
        primary_column = names.index(NOMINEE)
        w = well_weights(f[observed])
        change = outcome[observed] - basal[observed]
        issued_change = forecasts[observed, primary_column] - basal[observed]
        valid_ratio = observed & (basal != 0)
        # Subtracting the same basal measurement from every forecast and target
        # leaves all raw MAEs and rankings identical. Relative units change weights.
        report["change_from_basal"] = {
            "measured_wells": int(observed.sum()),
            "mae_by_method": "identical to pmol O2/min/well MAEs in all",
            "average_measured_change": float(w @ change),
            "average_predicted_change": float(w @ issued_change),
            "direction_agreement": float(
                w @ (np.sign(change) == np.sign(issued_change))
            ),
        }
        if valid_ratio.any():
            wr = well_weights(f[valid_ratio])
            relative_mae = wr @ (
                np.abs(forecasts[valid_ratio] - outcome[valid_ratio, None])
                / abs(basal[valid_ratio, None])
            )
            report["basal_relative_response"] = {
                "measured_nonzero_basal": int(valid_ratio.sum()),
                "negative_basal": int((valid_ratio & (basal < 0)).sum()),
                "mae_by_method": dict(zip(names, relative_mae.tolist(), strict=True)),
                "strongest_rival": min(
                    (name for name in names if name != NOMINEE),
                    key=lambda name: relative_mae[names.index(name)],
                ),
            }
        for tag, mask in parts.items():
            valid = mask & observed
            if not valid.any():
                report["panels"][tag] = {"issued": int(mask.sum()), "measurable": 0}
                continue
            args = (
                f[valid],
                outcome[valid],
                forecasts[valid],
                names,
                NOMINEE,
                2907 + i,
            )
            details, days, donors = comparison(
                *args, draws=draws if tag == "all" else 0
            )
            if tag == "all":
                if details["point_margin"] > 1e-12 and draws < 100000:
                    details, days, donors = comparison(*args, draws=100000)
                days.columns = names
                donors.columns = names
                days.to_csv(folder / "per_date_mae.csv.gz")
                donors.to_csv(folder / "per_donor_mae.csv.gz")
            details["issued"] = int(mask.sum())
            report["panels"][tag] = details
        out["sites"][site] = report
    immutable(root / "scores.json", out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("seal", "score"))
    a = p.parse_args()
    if a.stage == "seal":
        print(issue(a.root))
    else:
        print(
            {
                s: r["panels"]["all"]["point_margin"]
                for s, r in score(a.root)["sites"].items()
            }
        )
