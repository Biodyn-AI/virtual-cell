"""Verify all issued forecasts before comparing the external RNA rates on held genes."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_dry_mass_score import immutable
from repeat_erk_pulse_source import digest
from repeat_rna_count_uncertainty import KINDS
from repeat_rna_count_uncertainty_release import seal_pair
from repeat_rna_reference import NOMINEE, PUBLIC
from repeat_rna_splicing_release import (
    ENGINES,
    chromosomes,
    compare,
    counts_fraction,
    plate_comparison,
    score_banks,
)

ALPHA = 0.05 / (59 * 60)


def ordinary_names(kind):
    if kind in PUBLIC:
        return {
            f"reference_public/{scope}/{kind}/{mode}/{stat}"
            for scope in ("pooled", "site")
            for mode in ("direct", "residual")
            for stat in (
                "median",
                "quantile_average" if kind.startswith("kumo_") else "mean",
            )
        }
    kinds = {
        "conventional": (
            "extra_trees",
            "forest",
            "hist_absolute_error",
            "hist_squared_error",
            "linear",
            "nearest",
            "ridge",
        ),
        "boosted": ("catboost", "lightgbm", "xgboost"),
    }
    return {
        f"reference/{scope}/{mode}/{est}"
        for scope in ("pooled", "site")
        for mode in ("direct", "residual")
        for est in kinds[kind]
    }


def validate(bank, ids, expected):
    values = bank["values"]
    if (
        not np.array_equal(bank["ids"], ids)
        or sorted(bank["names"].tolist()) != sorted(expected)
        or values.shape != (len(ids), len(expected))
        or not ((values >= 0) & (values <= 1)).all()
    ):
        raise ValueError("Incomplete, reordered or invalid RNA forecasts")


def seal(root, parent, measurement):
    seal_pair(measurement, parent)
    registration = root / "registration.json"
    reg = json.loads(registration.read_text())
    if (
        reg["parent_outcomes_opened"]
        or digest(root / "registered_plan.md") != reg["plan"]
        or digest(parent / "packet_registry.json") != reg["parent_inputs"]
        or digest(measurement / "registration.json") != reg["parent56"]
    ):
        raise ValueError("Changed reference registration")
    public = root / "public_registry.json"
    pub = json.loads(public.read_text())
    if pub["packet"] != digest(root / "inputs/public_packet.npz") or pub[
        "registration"
    ] != digest(registration):
        raise ValueError("Changed reference design")
    with np.load(parent / "inputs/physical_packet.npz") as packet:
        ids = packet["query_ids"]
    original = parent / "repro/joint_reference_fold_0.npz"
    if digest(original) != reg["calibration_forecasts"][original.name]:
        raise ValueError("Changed development roster")
    with np.load(original) as initial:
        models = {*initial["names"], "reference/raw_published_decay"}
    records = {}
    seen = set()
    for kind in ("joint", "conventional", "boosted", *PUBLIC):
        path = root / "parts" / (kind + ".npz")
        certificate = path.with_suffix(".json")
        meta = json.loads(certificate.read_text())
        if digest(path) != meta["bank"] or meta["registration"] != digest(registration):
            raise ValueError("Changed RNA bank or receipt")
        if kind in PUBLIC and meta["public_registry"] != digest(public):
            raise ValueError("Different public model inputs")
        with np.load(path) as bank:
            expected = models if kind == "joint" else ordinary_names(kind)
            validate(bank, ids, expected)
            if set(expected) & seen:
                raise ValueError("Duplicate method name")
            seen.update(expected)
        records[kind] = {
            "receipt": digest(certificate),
            "bank": meta["bank"],
            "methods": len(expected),
            "issued_utc": meta["receipt_utc"],
        }
    if len(seen) != 127 or NOMINEE not in seen:
        raise ValueError("Missing registered RNA comparisons")
    immutable(
        root / "forecast_seal.json",
        {
            "nominee": NOMINEE,
            "registration": digest(registration),
            "parent_joint_seal": digest(measurement / "joint_forecast_seal.json"),
            "banks": records,
            "equal_input_methods": 127,
            "all_methods": 273,
            "n_queries": len(ids),
        },
    )


def score(root, parent, measurement, annotation):
    seal(root, parent, measurement)
    stamp = root / "forecast_seal.json"
    paths = [parent / "parts" / (k + ".npz") for k in ENGINES] + [
        measurement / "parts" / (k + ".npz") for k in KINDS
    ]
    added = [
        root / "parts" / (k + ".npz")
        for k in ("joint", "conventional", "boosted", *PUBLIC)
    ]
    score_banks(parent, annotation, paths + added, root, stamp, NOMINEE, ALPHA)
    # Recalculate the competitive bounds within just the equal-information field.
    # This avoids calling source rates a mechanistic advantage over methods that lack them.
    names, blocks = [], []
    for p in added:
        with np.load(p) as bank:
            names.extend(bank["names"].tolist())
            blocks.append(bank["values"])
    values = np.column_stack(blocks)
    with np.load(root / "inputs/public_packet.npz") as packet:
        ids, sites, coverage = (
            packet["query_" + k] for k in ("ids", "sites", "coverage")
        )
    mapping = chromosomes(annotation)
    report = {}
    for i, site in enumerate(("Utrecht", "Boston")):
        keep = sites == site
        with np.load(parent / "held" / (site + ".npz")) as z:
            d = dict(z)
        if str(d["joint_seal"]) != digest(
            measurement / "joint_forecast_seal.json"
        ) or not np.array_equal(
            ids[keep], np.array([site + "/" + g for g in d["genes"]])
        ):
            raise ValueError("Physical assays come from a different panel")
        truth = counts_fraction(d["sl"].sum(1), d["su"].sum(1))
        obs = np.isfinite(truth)
        predictions = values[keep]
        q = {"covered": {}}
        for n in range(3):
            used = (coverage[keep] == n) & obs
            q["covered"][str(n)] = {
                "eligible": int((coverage[keep] == n).sum()),
                "measured": int(used.sum()),
                "mae": dict(
                    zip(
                        names,
                        np.abs(predictions[used] - truth[used, None]).mean(0),
                        strict=True,
                    )
                ),
            }
        for kind, g in (
            ("gene", d["genes"]),
            ("chromosome", [mapping.get(k, "unmapped") for k in d["genes"]]),
        ):
            q[kind] = compare(
                truth[obs],
                predictions[obs],
                names,
                np.asarray(g)[obs],
                131072,
                5300 + 10 * i + (kind == "gene"),
                NOMINEE,
                ALPHA,
            )
        if site == "Utrecht":
            q["plate"] = plate_comparison(d, predictions, names, NOMINEE)
        report[site] = q
    immutable(
        root / "equal_input_results.json", {"seal": digest(stamp), "sites": report}
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("seal", "score"))
    for name in ("root", "parent", "measurement"):
        cli.add_argument(name, type=Path)
    cli.add_argument("annotation", nargs="?", type=Path)
    args = cli.parse_args()
    if args.stage == "seal":
        seal(args.root, args.parent, args.measurement)
    else:
        score(args.root, args.parent, args.measurement, args.annotation)
