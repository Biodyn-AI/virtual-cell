"""Audit per-donor missing isotope ratios in the already released Swiss turnover panel."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from repeat_turnover_external_data import SWISS, digest, verify_release


def channels(header, rows, genes, runs):
    gene_col = header.index("Gene names")
    qc = [
        header.index(c)
        for c in ("Only identified by site", "Reverse", "Potential contaminant")
    ]
    columns = {
        key: [
            header.index(c + " " + code)
            for c in ("Ratio H/L", "Intensity L", "Intensity H")
        ]
        for key, code in runs.items()
    }
    detections = {(g, h, d): np.zeros(3, bool) for g in genes for h, d in runs}
    for row in rows:
        names = {v.strip().upper() for v in row[gene_col].split(";") if v.strip()}
        if len(names) != 1 or any(row[i].strip() for i in qc):
            continue
        gene = next(iter(names))
        if gene not in genes:
            continue
        for (h, d), indices in columns.items():
            for j, i in enumerate(indices):
                try:
                    value = float(row[i])
                except ValueError:
                    continue
                detections[gene, h, d][j] |= np.isfinite(value) and value > 0
    report = {}
    for hour in sorted({h for h, _ in runs}):
        ratio, old, new = np.array(
            [v for (_, h, _), v in detections.items() if h == hour]
        ).T
        report[hour] = {}
        for label, valid in (("present", ratio), ("absent", ~ratio)):
            report[hour]["ratio_" + label] = {
                "n": int(valid.sum()),
                "light_detected": int((old & valid).sum()),
                "heavy_detected": int((new & valid).sum()),
                "light_only": int((old & ~new & valid).sum()),
                "both": int((new & old & valid).sum()),
                "none": int((~new & ~old & valid).sum()),
            }
    return report


def evaluate(root):
    verify_release(root)
    overlap = []
    for site in ("swiss", "dundee"):
        with (
            np.load(root / "features" / f"{site}.npz") as f,
            np.load(root / f"{site}_truth.npz") as truth,
        ):
            if not np.array_equal(f["ids"], truth["ids"]):
                raise ValueError("Measured and issued gene rows differ")
            overlap.append(
                set(
                    f["ids"][
                        (~f["anchor"])
                        & f["eligible"]
                        & np.isfinite(truth["late"]).any(1)
                    ]
                )
            )
    source = root / "source/swiss_proteinGroups.txt"
    expected = json.loads((root / "source/swiss_verified.json").read_text())["sha256"]
    if digest(source) != expected:
        raise ValueError("Source proteinGroups archive changed")
    runs = {(h, d): codes[h == 24] for d, codes in SWISS.items() for h in (6, 24)}
    csv.field_size_limit(32 * 1024**2)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        r = csv.reader(stream, delimiter="\t")
        return channels(next(r), r, set.intersection(*overlap), runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    opt = parser.parse_args()
    print(json.dumps(evaluate(opt.root), indent=2, allow_nan=False))
