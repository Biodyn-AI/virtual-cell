"""Compare frozen growth-factor forecasts and an independent MCF10A AKT assay."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from acute_signal_transfer import MARKERS, TIMES


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def summaries(rows, tier):
    """Give each receiving line and then each marker equal weight."""
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        for method, prediction in row["predictions"].get(tier, {}).items():
            grouped[row["cell"]][row["condition"][3]][method].append(
                abs(prediction - row["observed"])
            )
    by_cell = {
        cell: {
            m: {k: mean(v) for k, v in counts.items()} for m, counts in markers.items()
        }
        for cell, markers in grouped.items()
    }
    per_marker = {
        m: {
            k: mean(sets[m][k] for sets in by_cell.values() if m in sets)
            for k in next(sets[m] for sets in by_cell.values() if m in sets)
        }
        for m in MARKERS
        if any(m in sets for sets in by_cell.values())
    }
    return {
        "cells": len(by_cell),
        "observations": sum(tier in r["predictions"] for r in rows),
        "by_marker": per_marker,
        "MAE": {
            k: mean(v[k] for v in per_marker.values())
            for k in next(iter(per_marker.values()))
        },
        "by_cell": {
            c: {
                k: mean(v[k] for v in markers.values())
                for k in next(iter(markers.values()))
            }
            for c, markers in by_cell.items()
        },
    }


def independent(root, assays, native):
    base = read(root / "lyashenko_akt_nominal.json.gz")
    assay = read(root / "lyashenko_akt_independent_transfer.json.gz")["EGF_first_step"][
        "nominal"
    ]
    observed = assay["measured"]
    rows = {}
    for dose in (1, 100):
        for clock in TIMES:
            i = base["first_step_min"].index(clock)
            j = base["first_step_EGF_ng_ml"].index(dose)
            condition = ("EGF", dose, clock, "pAkt")
            preds = {"native": native[condition], "no_change": 0.0}
            for label, dataset in assays.items():
                record = next(
                    r
                    for r in dataset
                    if r["cell"] == "MCF 10A"
                    and r["split"] == "leave_cell"
                    and tuple(r["condition"]) == condition
                )
                preds.update(
                    {
                        label + "_" + method: v
                        for method, v in record["predictions"]["de_novo"].items()
                        if method != "no_change"
                    }
                )
                preds[label + "_direct_transfer"] = record["observed"]
            rows[dose, clock] = dict(
                observed=math.log2(observed[j][i] / observed[0][i]), predictions=preds
            )
    raw = {
        m: mean(abs(r["observed"] - r["predictions"][m]) for r in rows.values())
        for m in rows[1, 10]["predictions"]
    }
    anchor = rows[1, 10]
    conditional = {}
    for method, old in anchor["predictions"].items():
        donor_excess = 2**old - 1
        if donor_excess <= 0:
            continue
        diffs = []
        for key, r in rows.items():
            if key == (1, 10):
                continue
            projected = (
                1
                + (2 ** anchor["observed"] - 1)
                * (2 ** r["predictions"][method] - 1)
                / donor_excess
            )
            if projected <= 0:
                break
            diffs.append(abs(math.log2(projected) - r["observed"]))
        if len(diffs) == 5:
            conditional[method] = mean(diffs)
    conditional["anchor_persistence"] = mean(
        abs(r["observed"] - anchor["observed"])
        for key, r in rows.items()
        if key != (1, 10)
    )
    conditional["no_change"] = mean(
        abs(r["observed"]) for key, r in rows.items() if key != (1, 10)
    )
    return {
        "MAE_raw": raw,
        "MAE_with_1ng_10min_anchor": conditional,
        "rows": [{"dose": d, "time": t, **r} for (d, t), r in rows.items()],
    }


def review(root, sources):
    frozen = read(root / "acute_signal_transfer_frozen.json.gz")
    held = read(root / "acute_signal_transfer_rows.json.gz")
    if frozen["source_sha256"] != held["source_sha256"]:
        raise ValueError("Source mismatch")
    native_grades = [read(sources / f"native_{tol}.json") for tol in ("1e-8", "1e-10")]
    values = [{tuple(r[:4]): r[4] for r in g["rows"]} for g in native_grades]
    if native_grades[0]["model_sha256"] != native_grades[1]["model_sha256"]:
        raise ValueError("Native model mismatch")
    spread = max(abs(v - values[0][c]) for c, v in values[1].items())
    if spread > 1e-4:
        raise ValueError(f"Native solver spread {spread}")
    summary = {}
    for label, rows in held["assays"].items():
        sealed = {
            (tuple(r["condition"]), r["split"]): r["predictions"]
            for r in frozen["assays"][label]
        }
        for r in rows:
            if (
                r["cell"] == "MCF 10A"
                and r["predictions"] != sealed[tuple(r["condition"]), r["split"]]
            ):
                raise ValueError("Saved forecasts used receiver outcomes")
        groups = {
            "all_cells": [r for r in rows if r["split"] == "leave_cell"],
            "four_normals_omitted": [r for r in rows if r["split"] == "omit_normal"],
            "MCF10A": [
                r for r in rows if r["cell"] == "MCF 10A" and r["split"] == "leave_cell"
            ],
            "MCF10A_without_normal_donors": [
                r
                for r in rows
                if r["cell"] == "MCF 10A" and r["split"] == "omit_normal"
            ],
        }
        native_panel = []
        for r in groups["MCF10A"]:
            c = tuple(r["condition"])
            if c not in values[1]:
                continue
            p = dict(r["predictions"]["de_novo"])
            p["native"] = values[1][c]
            p["native_ambiguous_AKT"] = (
                values[1][(*c[:3], "pAkt_with_mono")] if c[3] == "pAkt" else p["native"]
            )
            native_panel.append({**r, "predictions": {"de_novo": p}})
        summary[label] = {
            g: {t: summaries(v, t) for t in ("de_novo", "with_EGF")}
            for g, v in groups.items()
        }
        summary[label]["native_coverage"] = summaries(native_panel, "de_novo")
    return {
        "sources_sha256": frozen["source_sha256"],
        "frozen_sha256": hashlib.sha256(
            (root / "acute_signal_transfer_frozen.json.gz").read_bytes()
        ).hexdigest(),
        "rows_sha256": hashlib.sha256(
            (root / "acute_signal_transfer_rows.json.gz").read_bytes()
        ).hexdigest(),
        "native_sha256": native_grades[0]["model_sha256"],
        "native_tolerance_spread": spread,
        "summary": summary,
        "Lyashenko": independent(root, held["assays"], values[1]),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("source_dir", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            review(args.results, args.source_dir),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
