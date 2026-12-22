"""Freeze every three-clock forecast, release only matched physical outcomes and score whole dates."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

BANKS = (
    "classical",
    "bounded",
    "chronos2",
    "chronos3",
    "matched_tabicl",
    "matched_tabdpt",
    "matched_kumo_large",
    "matched_boosted",
)
NOMINEE = "project/selected"
ALPHA = 0.05 / (36 * 37 * 2)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def assemble(parts, ids):
    output = {}
    for part in parts:
        with np.load(part) as bank:
            issued = bank["ids"].tolist()
            if (
                len(set(issued)) != len(ids)
                or set(issued) != set(ids)
                or len(issued) != len(ids)
            ):
                raise ValueError(f"{part.name} has different physical units")
            positions = {v: i for i, v in enumerate(issued)}
            vals = bank["values"][[positions[v] for v in ids]]
            names = bank["names"].tolist()
            if vals.shape != (len(ids), len(names)) or not np.isfinite(vals).all():
                raise ValueError("Invalid complete receiving forecast")
            for j, name in enumerate(names):
                # The matched public code writes short procedure names, label them by its engine.
                key = (
                    part.stem.split("_matched_")[-1] + "/" + name
                    if "_matched_" in part.stem
                    else name
                )
                if key == "standard/fixed_logistic":
                    key = "standard/damped_count"
                if key in output:
                    raise ValueError("Repeated method identity")
                output[key] = vals[:, j]
    names = sorted(output)
    return names, np.array([output[n] for n in names])


def dependencies(stage, source):
    from repeat_three_clock_measure_cohort import inputs

    local = [
        stage / p
        for p in (
            "nomination.json",
            "historical.csv.gz",
            "historical_arrays.npz",
            "historical_oof.npz",
            "repro/development_packet.tgz",
            "repro/early_berlin_linux_review.json",
            "repro/public_model_provenance.json",
        )
    ]
    local += sorted((stage / "repro").glob("*.md")) + sorted(
        (stage / "repro/frozen_code").glob("*.py")
    )
    for site in ("berlin", "munich"):
        local += [
            stage / "receiving" / (site + ".csv"),
            stage / (site + "_forecasts.npz"),
        ]
        local += [stage / "parts" / f"{site}_{b}.npz" for b in BANKS]
    lab = source / "Munich"
    other = [
        source / "Berlin/article.json",
        source / "Berlin/early_projection.json",
        lab / "metadata_roster.json",
        lab / "url_list.txt",
    ]
    other.extend(sorted((source / "Berlin/original_blinded").glob("*.xlsx")))
    for name in (
        "frozen_choice",
        "measurement_acceptance",
        "calibration_reference",
        "check_reference",
    ):
        other.append(lab / "calibration" / (name + ".json"))
    for name in (
        "frozen_choice",
        "fresh_roster",
        "fresh_counts",
        "independent_check",
        "spatial_validation",
        "native_linux_review",
    ):
        other.append(lab / "public_reader" / (name + ".json"))
    other += sorted((lab / "public_reader").glob("early_shard_*.jsonl"))
    other += sorted((lab / "public_reader/packages").glob("*.whl"))
    other += [
        lab / "public_reader/network_architecture.json",
        lab / "public_reader/network_parameters.npz",
    ]
    other.append(lab / "public_reader/weights/python_2D_versatile_fluo.zip")
    for field in inputs(lab):
        directory = lab / "fields" / (field["date"] + "_" + field["field"])
        other.append(directory / "early_source.json")
        other.extend(directory / f"hour_{h:02d}.zlib" for h in (0, 12, 24))
    return {
        "model": {str(p.relative_to(stage)): sha(p) for p in local},
        "source": {str(p.relative_to(source)): sha(p) for p in other},
    }


def seal(stage, source):
    if (stage / "joint_numeric_seal.json").exists() or any(
        (stage / "receiving").glob("*_held.csv")
    ):
        raise ValueError("A prior seal or target exists")
    panels = {}
    for site in ("berlin", "munich"):
        query = pd.read_csv(stage / "receiving" / (site + ".csv"), dtype={"date": str})
        ids = query.group_id.tolist()
        names, forecasts = assemble(
            [stage / "parts" / f"{site}_{b}.npz" for b in BANKS], ids
        )
        origin = query.count24.to_numpy(float)
        # Enforce the physical lower boundary uniformly, prior to either site's measurement.
        counts = np.maximum(0, (origin + 1) * np.exp2(forecasts) - 1)
        if not np.isfinite(counts).all() or NOMINEE not in names:
            raise ValueError("Invalid admissible nuclear-count forecast")
        values = np.log2((counts + 1) / (origin + 1))
        np.savez_compressed(
            stage / (site + "_forecasts.npz"),
            ids=np.asarray(ids),
            names=np.asarray(names),
            values=values,
            counts=counts,
            original_growth=forecasts,
        )
        panels[site] = {
            "rows": len(ids),
            "dates": query.date.value_counts().to_dict(),
            "methods": len(names),
            "roster": names,
        }
    if panels["berlin"]["roster"] != panels["munich"]["roster"]:
        raise ValueError("The institutions have different competing procedures")
    nomination = json.loads((stage / "nomination.json").read_text())["nominee"]
    aliases = (
        [nomination["kinetic"], "ablation/kinetic_only"]
        if nomination["weight"] == 1
        else []
    )
    write(
        stage / "joint_numeric_seal.json",
        {
            "family": 36,
            "nominee": NOMINEE,
            "nomination": nomination,
            "exact_recipe_aliases": aliases,
            "sites": panels,
            "files": dependencies(stage, source),
            "alpha_per_institution": ALPHA,
            "original_munich_measurement_valid": False,
            "published_munich_measurement_validated_on_fresh_early_images": True,
        },
    )


def verify(stage, source):
    record = json.loads((stage / "joint_numeric_seal.json").read_text())
    for key, root in (("model", stage), ("source", source)):
        for path, expected in record["files"][key].items():
            if sha(root / path) != expected:
                raise ValueError("Sealed dependency changed: " + path)
    return record


def compare(names, pred, truth, dates, exclude):
    nominal = names.index(NOMINEE)
    include = np.array(
        [i for i, n in enumerate(names) if i != nominal and n not in exclude]
    )
    loss = np.abs(pred - truth)
    days = np.unique(dates)
    errors = np.column_stack([loss[:, dates == day].mean(axis=1) for day in days])
    mean = errors.mean(axis=1)
    best = int(include[np.argmin(mean[include])])
    n = len(days)
    if n**n <= 1000000:
        draws = np.array(list(itertools.product(range(n), repeat=n)))
    else:
        draws = np.random.default_rng(361236).integers(n, size=(250000, n))
    # Frequency weights give the exact mean for each ordered physical-date resample.
    weights = np.column_stack([(draws == j).mean(axis=1) for j in range(n)])
    aggregate = weights @ errors.T
    margins = aggregate[:, include].min(axis=1) - aggregate[:, nominal]
    lower = float(np.quantile(margins, ALPHA, method="lower"))
    return {
        "cases": len(dates),
        "dates": days.tolist(),
        "methods": 1 + len(include),
        "ordered_draws": len(draws),
        "nominee_mae": float(mean[nominal]),
        "best_rival": names[best],
        "best_rival_mae": float(mean[best]),
        "point_rank": 1 + int(np.sum(mean[include] < mean[nominal] - 1e-12)),
        "point_margin": float(mean[best] - mean[nominal]),
        "adjusted_lower": lower,
        "adjusted_success": lower > 1e-12,
        "paired_95_interval": [float(np.quantile(margins, q)) for q in (0.025, 0.975)],
        "minimum_all_dates_same_sign_one_sided_p": 2 ** (-n),
        "by_method": {
            names[i]: {
                "date_balanced": float(mean[i]),
                "individual_weighted": float(loss[i].mean()),
                "per_date": dict(zip(days, errors[i].tolist(), strict=True)),
            }
            for i in [nominal, *include]
        },
    }


def release_berlin(stage, source):
    from repeat_three_clock_berlin import examine_book

    verify(stage, source)
    use = json.loads((source / "Berlin/early_projection.json").read_text())["rows"]
    known = {(r["date"], r["vessel"], r["well"]): r["file"] for r in use}
    observed = {}
    for path in sorted((source / "Berlin/original_blinded").glob("*.xlsx")):
        rows, _ = examine_book(path, late=True)
        for r in rows:
            key = (r["date"], r["vessel"], r["well"])
            if known.get(key) != path.name:
                continue
            if key in observed:
                raise ValueError("Repeated enrolled Berlin identity")
            observed[key] = r["samples"]["36"]
    if set(observed) != set(known):
        raise ValueError("Original released roster differs")
    rows = [
        {"group_id": json.dumps(["Berlin", *k], separators=(",", ":")), "count36": v}
        for k, v in observed.items()
    ]
    pd.DataFrame(rows).to_csv(stage / "receiving/berlin_held.csv", index=False)


def score(stage, source):
    receipt = verify(stage, source)
    results = {}
    for site in ("berlin", "munich"):
        q = pd.read_csv(stage / "receiving" / (site + ".csv"), dtype={"date": str})
        t = pd.read_csv(stage / "receiving" / (site + "_held.csv"))
        rows = q.merge(
            t[["group_id", "count36"]], on="group_id", validate="one_to_one", how="left"
        )
        if set(rows.group_id) != set(t.group_id):
            raise ValueError("Released physical roster changed")
        with np.load(stage / (site + "_forecasts.npz")) as bank:
            if rows.group_id.tolist() != bank["ids"].tolist():
                raise ValueError("Forecast and score identities differ")
            names = bank["names"].tolist()
            for group in (
                ["berlin"] if site == "berlin" else ["munich_DMSO", "munich_untreated"]
            ):
                allowed = (
                    np.ones(len(rows), bool)
                    if site == "berlin"
                    else rows.role.eq(group.split("_")[1]).to_numpy()
                )
                joined = allowed & np.isfinite(rows.count36.to_numpy())
                final = rows.count36.to_numpy()[joined]
                baseline = rows.count24.to_numpy()[joined]
                dates = rows.date.to_numpy(str)[joined]
                results[group] = {
                    "issued": int(allowed.sum()),
                    "evaluable": int(joined.sum()),
                }
                for scale, key, y in (
                    ("log2", "values", np.log2((final + 1) / (baseline + 1))),
                    ("nuclei", "counts", final),
                ):
                    results[group][scale] = {
                        label: compare(names, bank[key][:, joined], y, dates, ignore)
                        for label, ignore in (
                            ("all_rows", set()),
                            (
                                "all_distinct_recipes",
                                set(receipt["exact_recipe_aliases"]),
                            ),
                        )
                    }
    write(
        stage / "scores.json",
        {
            "primary_two_laboratory_superiority": False,
            "different_recipe_sensitivity_advantage_both": all(
                results[s]["log2"]["all_distinct_recipes"]["adjusted_success"]
                for s in ("berlin", "munich_DMSO")
            ),
            "comparison": results,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("source", type=Path)
    cli.add_argument("action", choices=("seal", "verify", "berlin", "score"))
    p = cli.parse_args()
    {"seal": seal, "verify": verify, "berlin": release_berlin, "score": score}[
        p.action
    ](p.stage, p.source)
