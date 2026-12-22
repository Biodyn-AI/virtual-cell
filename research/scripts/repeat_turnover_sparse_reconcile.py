"""Reconcile released sparse-protein errors and count the peptides supporting each held target."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def score_agreement(main, audit):
    if (main["issued"], main["scored"]) != (audit["issued"], audit["measured"]):
        raise ValueError("Issued or measured protein denominator differs")
    site = {k: v["mae"] for k, v in main.get("scores", {}).items()} or main.get(
        "descriptive_mae", {}
    )
    pairs = [(site, audit.get("all_mae", {}))]
    first, second = main["per_series"], audit.get("per_series", {})
    if first.keys() != second.keys():
        raise ValueError("Physical replicate identities differ")
    for series, r in first.items():
        if r["measured"] != second[series]["genes"]:
            raise ValueError("Physical replicate denominator differs")
        pairs.append((r["mae"], second[series]["mae"]))
    errors = []
    for a, b in pairs:
        if a.keys() != b.keys():
            raise ValueError("Complete competitor bank differs")
        errors.extend(abs(v - b[k]) for k, v in a.items())
    maximum = max(errors, default=0.0)
    if maximum > 1e-12:
        raise ValueError("Numerical score differs between implementations")
    return len(errors), maximum


def summarize(root):
    def read(path):
        return json.loads(path.read_text())

    main = read(root / "scores.json")
    audit = read(root / "controls/independent_physical_scores.json")
    seal = digest(root / "release.json")
    if seal != audit["release_sha256"]:
        raise ValueError("Auditor used a different release")
    summary = {
        "release_sha256": seal,
        "nominee": main["nominee"],
        "sites": {},
        "scores_checked": 0,
        "maximum_score_difference": 0.0,
    }
    for panel, block in main["panels"].items():
        site, roster = panel.split("_", 1)
        native = read(root / "controls" / f"{site}_truth_source_review.json")
        if native["held_release_sha256"] != seal:
            raise ValueError("Native audit used a different release")
        series = defaultdict(lambda: defaultdict(set))
        for filename, registration in native["physical_fractions"].items():
            f = root / filename
            if digest(f) != registration["sha256"]:
                raise ValueError("A held peptide fraction changed")
            physical = f.name.split("_")[0]
            observed = series[physical]
            for gene, sequence, _ in read(f)["peptide_ratios"]:
                observed[gene.upper()].add(sequence)
        folder = root if roster == "primary" else root / "site_specific"
        with (
            np.load(folder / f"{site}_blind.npz") as early,
            np.load(folder / f"{site}_truth.npz") as late,
        ):
            if not np.array_equal(early["ids"], late["ids"]):
                raise ValueError("Roster mismatch")
            held = ~early["anchor"]
            genes = early["gene"][held]
            counts = np.asarray(
                [
                    [len(row.get(g.upper(), set())) for g in genes]
                    for row in series.values()
                ]
            ).max(0)
            if not np.array_equal(counts >= 2, np.isfinite(late["late"][held]).any(1)):
                raise ValueError("Backbone ascertainment failed")
        output = {
            "physical_series": len(series),
            "native_peptide_rows": sum(
                r["peptides"] for r in native["physical_fractions"].values()
            ),
            "observed_backbones_in_best_covered_series": {
                "zero": int((counts == 0).sum()),
                "one": int((counts == 1).sum()),
                "two_or_more": int((counts >= 2).sum()),
            },
            "assays": {},
        }
        for group, m in block["assays"].items():
            a = audit["panels"][panel][group]
            n, err = score_agreement(m, a)
            summary["scores_checked"] += n
            summary["maximum_score_difference"] = max(
                summary["maximum_score_difference"], err
            )
            values = {
                k: m[k]
                for k in ("issued", "scored", "rank", "mae", "best", "best_mae", "gain")
                if k in m
            }
            if "independent_intervals" in a:
                values["independent_intervals"] = a["independent_intervals"]
            ref = a.get("physical_repeat", {})
            if ref.get("proteins", 0):
                values["physical_repeat"] = {
                    k: ref[k] for k in ("proteins", "mean_other_dishes")
                }
                values["physical_repeat"]["nominee_on_the_same_physical_assays"] = ref[
                    "models"
                ][main["nominee"]]
            output["assays"][group] = values
        summary["sites"][panel] = output
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    save_json(args.output, summarize(args.root))
