"""Recount JUMP fields after a two-laboratory seal and score the original dated acquisitions."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from repeat_label_free_count_issue import digest, protected_json
from repeat_label_free_count_jump_gate import verify_release
from repeat_label_free_count_jump_projection import fetch, read_count, read_nuclei
from repeat_label_free_count_jump_score import exact_date_margins
from repeat_label_free_count_score import evaluate


def measurements(row, images, objects):
    count = read_count(images, row)
    n = read_nuclei(objects, count["image_number"])
    if n != count["count"] or count["including_edges"] < count["count"]:
        raise ValueError(f"Original per-image and object measurements disagree: {row}")
    return {
        **count,
        "object_recount": n,
        "image_csv_sha256": hashlib.sha256(images).hexdigest(),
        "nuclei_csv_sha256": hashlib.sha256(objects).hexdigest(),
    }


def release(jump, workers):
    seal = verify_release(jump)
    roster = json.loads((jump / "source_roster.json").read_text())
    rows = [r for r in roster if r["role"] == "held"]
    destination = jump / "source_release"

    def one(row):
        folder = destination / row["id"]
        folder.mkdir(parents=True, exist_ok=True)
        record = measurements(
            row,
            fetch(folder, row["image_table"], "images.csv.gz"),
            fetch(folder, row["object_table"], "nuclei.csv.gz"),
        )
        record.update(
            id=row["id"], site=row["site"], date=row["group"], plate=row["plate"]
        )
        protected_json(folder / "reference.json", record)
        return record

    with ThreadPoolExecutor(max_workers=workers) as pool:
        counts = list(pool.map(one, rows))
    protected_json(
        destination / "physical_counts.json",
        {"joint_forecast_sha256": seal, "measurements": counts},
    )


def score(jump, draws=1000000):
    seal = verify_release(jump)
    source = jump / "source_release/physical_counts.json"
    measurement = json.loads(source.read_text())
    if measurement["joint_forecast_sha256"] != seal:
        raise ValueError(
            "Original source reference belongs to a different forecast seal"
        )
    nominate = json.loads((jump / "joint_numeric_seal.json").read_text())["nominee"]
    results = {}
    for site in [5, 10]:
        local = [r for r in measurement["measurements"] if r["site"] == site]
        dates = [r["date"] for r in local]
        pairs = {(r["date"], r["plate"]) for r in local}
        if len(pairs) != len(set(dates)) or len(pairs) != len({p for d, p in pairs}):
            raise ValueError(
                "Inspect date/plate dependence against the registered source"
            )
        with np.load(
            jump / "issued" / str(site) / "forecasts.npz", allow_pickle=False
        ) as z:
            if z["ids"].tolist() != [r["id"] for r in local]:
                raise ValueError("Native field order differs from frozen forecast")
            names, values = z["names"].tolist(), z["values"]
        results[str(site)] = {"one_to_one_dates_and_plates": sorted(pairs)}
        for endpoint in ["count", "including_edges"]:
            truth = np.array([r[endpoint] for r in local])
            results[str(site)][endpoint] = {
                "numerical": evaluate(
                    names,
                    values,
                    truth,
                    dates,
                    nominate,
                    draws,
                    seed=540054 + site,
                    family=54,
                ),
                "exact_date_signs": exact_date_margins(
                    names, values, truth, dates, nominate
                ),
            }
    protected_json(
        jump / "physical_scores.json",
        {
            "joint_numeric_seal": seal,
            "original_counts_sha256": digest(source),
            "sites": results,
            "positive_lower_margin_both_laboratories": all(
                v["count"]["numerical"]["superior"] for v in results.values()
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jump", type=Path)
    parser.add_argument("action", choices=["release", "score"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.action == "release":
        release(args.jump, args.workers)
    else:
        score(args.jump)
