"""Recompute the NCI growth results and reconstruct sampled rich inputs from original wells."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_matrix_monotherapy_score import joined, seal


def read_original(source):
    with zipfile.ZipFile(source) as book, book.open(book.namelist()[0]) as blob:
        yield from enumerate(csv.DictReader(io.TextIOWrapper(blob)))


def axis(row, n):
    if not row["NSC" + n] or not row["CONC" + n]:
        return None
    d = float(row["CONC" + n])
    return (
        (row["NSC" + n], row["SAMPLE" + n], d, row["CONCUNIT" + n]) if d > 0 else None
    )


def verify(root):
    nominee = seal(root)["nominee"]
    reported = json.loads((root / "monotherapy/scores.json").read_text())
    output = {}
    selected = {}
    indices = set()
    mono_keys = set()
    for site in ("FF", "FG"):
        ids, bank, _ = joined(root, site)
        roster = (
            pd.read_csv(root / "analog" / f"{site}_roster.csv.gz")
            .set_index("id")
            .loc[ids]
        )
        truth = np.load(root / "analog" / f"{site}_truth.npz")
        assert np.array_equal(truth["ids"], ids)
        y = truth["y"]
        frame = pd.DataFrame({k: np.abs(v - y) for k, v in bank.items()})
        mae = frame.groupby(roster.pair.to_numpy()).mean().mean()
        diffs = [
            abs(score - reported[site]["method_scores"][key]["mae"])
            for key, score in mae.items()
        ]
        calculated = (
            bank["tabicl/interaction_coons/averaged/median"]
            + np.mean(
                [
                    bank[f"{kind}/{label}"]
                    for kind in ("boost", "extra")
                    for label in ("direct", "expected", "interaction_coons")
                ],
                axis=0,
            )
        ) / 2
        if max(diffs) > 1e-10 or np.max(abs(calculated - bank[nominee])) > 1e-12:
            raise ValueError(f"{site} published scores or selected model differ")
        x = np.load(root / "monotherapy/confirmation" / f"{site}_inputs.npz")["xq"]
        chosen = sorted(
            range(len(ids)),
            key=lambda j: hashlib.sha256(
                ("f13-source-review/" + ids[j]).encode()
            ).hexdigest(),
        )[:24]
        for j in chosen:
            rows = roster.iloc[j]
            coordinates = [int(rows[f"r{k}"]) for k in range(8)]
            selected[ids[j]] = site, coordinates, int(rows.center), x[j], y[j]
            indices.update(coordinates + [int(rows.center)])
        output[site] = {
            "methods": len(bank),
            "matrices": len(ids),
            "largest_independent_mae_error": max(diffs),
            "nominee_reconstruction_maximum_error": float(
                np.max(abs(calculated - bank[nominee]))
            ),
            "sampled_physical_matrices": len(chosen),
        }
    source = root / "source/ComboDrugGrowth_Nov2017.zip"
    cases = {}
    for i, row in read_original(source):
        if i not in indices:
            continue
        src = (row["SCREENER"], row["STUDY"], row["CELLNAME"])
        cases[i] = (
            src,
            axis(row, "1"),
            axis(row, "2"),
            float(row["PERCENTGROWTH"]),
            float(row["CONTROLVALUE"]),
            float(row["TZVALUE"]),
        )
    for _, coords, center, _, _ in selected.values():
        for j in (1, 2):
            for i in (coords[0], center, coords[-1]):
                mono_keys.add((cases[i][0], cases[i][j]))
    mono = defaultdict(list)
    for _, row in read_original(source):
        if row["VALID"] != "Y":
            continue
        src = (row["SCREENER"], row["STUDY"], row["CELLNAME"])
        if src[0] not in ("FF", "FG"):
            continue
        if row["NSC1"] and row["NSC2"]:
            continue
        a = axis(row, "1") or axis(row, "2")
        if (src, a) in mono_keys:
            mono[src, a].append(float(row["PERCENTGROWTH"]))
    for site in output:
        errors = []
        nmonos = 0
        for exam, coords, center, x, y in selected.values():
            if exam != site:
                continue
            entries = [cases[i] for i in coords]
            r = cases[center]
            errors.extend(abs(np.array([c[3] for c in entries]) - x[:8]))
            errors.extend(
                [
                    abs(r[3] - y),
                    abs(np.median([c[4] for c in entries]) - x[16]),
                    abs(np.median([c[5] for c in entries]) - x[17]),
                ]
            )
            for rank in (0, 1):
                for j, i in enumerate((coords[0], center, coords[-1])):
                    k = (cases[i][0], cases[i][rank + 1])
                    if not mono[k]:
                        raise ValueError("Missing original single-drug row")
                    nmonos += len(mono[k])
                    errors.append(abs(np.median(mono[k]) - x[10 + 3 * rank + j]))
        if max(errors) > 1e-9:
            raise ValueError(f"{site} original NCI measurement mismatch {max(errors)}")
        output[site].update(
            original_values_checked=len(errors),
            original_single_drug_observations=nmonos,
            largest_original_difference=float(max(errors)),
        )
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    a.output.write_text(json.dumps(verify(a.root), indent=2) + "\n")
