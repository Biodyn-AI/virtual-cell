"""Audit prefix-only raw OCR against independent Wave exports and retain every error."""

import argparse
import csv
import json
import zipfile
from pathlib import Path
import numpy as np
from repeat_dry_mass_score import immutable
from repeat_fibroblast_respiration_data import sha
from repeat_fibroblast_respiration_native import measured_rates


def finish(root, primary):
    f = primary / "Columbia"
    with (f / "early.csv").open() as stream:
        known = list(csv.DictReader(stream))
    with (f / "calibration_cycles.csv").open() as stream:
        calibration = {r["well_id"]: r for r in csv.DictReader(stream)}
    reg = json.loads((f / "source_registry.json").read_text())
    remote = root / "native_full_measurements.jsonl"
    extra = root / "native_completion.jsonl"
    done = {}
    for path in (remote, extra):
        if path.exists():
            for line in path.read_text().splitlines():
                if not line.endswith("}"):
                    continue
                r = json.loads(line)
                key = (r["plate"], r["measurement"])
                if key in done:
                    raise ValueError("Duplicate physical source review")
                done[key] = r
    total = 0
    with (
        zipfile.ZipFile(
            primary / "source/Columbia/Seahorse_bioenergetics_raw_data.zip"
        ) as archive,
        extra.open("a") as out,
    ):
        for plate, v in reg["matched_plates"].items():
            if not v["originals"]:
                continue
            roster = [r for r in known if r["plate"] == plate]
            if not roster:
                continue
            base, after = v["config"]["stages"]
            fields = [
                (
                    base,
                    {
                        (r["well"], k): float(r["basal" + str(i)])
                        for r in roster
                        for i, k in enumerate(base)
                    },
                )
            ]
            if roster[0]["role"] == "calibration":
                fields.append(
                    (
                        after,
                        {
                            (r["well"], k): float(
                                calibration[r["well_id"]]["cycle" + str(i)]
                            )
                            for r in roster
                            for i, k in enumerate(after)
                        },
                    )
                )
            for cycles, recorded in fields:
                total += 1
                if (plate, cycles[-1]) in done:
                    continue
                readings, meta = measured_rates(
                    archive.read(v["originals"][0]), cycles[-1]
                )
                errors = [
                    abs(r["ocr"] - recorded[r["well"], r["cycle"]])
                    for r in readings
                    if (r["well"], r["cycle"]) in recorded
                    and np.isfinite(recorded[r["well"], r["cycle"]])
                ]
                rec = {
                    "plate": plate,
                    "measurement": cycles[-1],
                    "tables": meta["tables"],
                    "errors": errors,
                    "engine": "same pinned native Rust release on macOS",
                }
                done[plate, cycles[-1]] = rec
                out.write(json.dumps(rec, allow_nan=False) + "\n")
                out.flush()
    values = np.array([v for r in done.values() for v in r.get("errors", [])])
    if len(done) != total or not len(values):
        raise ValueError("Incomplete original-source review")
    m, q = float(np.median(values)), float(np.quantile(values, 0.99))
    summary = {
        "panels": total,
        "matched_native_wave_measurements": len(values),
        "median_absolute_error": m,
        "q99_absolute_error": q,
        "max_absolute_error": float(values.max()),
        "passed_registered_tolerance": bool(m <= 0.2 and q <= 1),
        "per_panel": {
            plate
            + "/"
            + str(k): {
                "measurements": len(r.get("errors", [])),
                "median": float(np.median(r["errors"])) if r.get("errors") else None,
                "q99": (
                    float(np.quantile(r["errors"], 0.99)) if r.get("errors") else None
                ),
                "original_file": reg["matched_plates"][plate]["originals"][0],
            }
            for (plate, k), r in done.items()
        },
        "raw_error_files": {p.name: sha(p) for p in (remote, extra)},
    }
    immutable(root / "wave_concordance.json", summary)
    print({k: v for k, v in summary.items() if not isinstance(v, dict)}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("primary", type=Path)
    a = p.parse_args()
    finish(a.root, a.primary)
