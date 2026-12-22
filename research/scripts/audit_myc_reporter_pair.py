"""Test prespecified two-spectrum quantitative compositions of deposited MYC peptide rows."""

import argparse
from collections import defaultdict
import gzip
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from audit_myc_ms2_interference import checked
from audit_myc_reporter_correspondence import calibrate, compatible_precursors, search_identity, source_rows
from score_myc_raw_spectra import is_decoy, protein_ids


def pair_discrepancy(first, second, deposited, occupied, fit_weight):
    """Fit on occupied measurements and independently check every source-positive channel."""
    valid = np.isfinite(deposited) & (deposited > 0)
    training = valid & occupied
    if training.sum() < 2 or not all(
        np.all(np.isfinite(raw[valid]) & (raw[valid] > 0)) for raw in (first, second)
    ):
        return None
    weight = 0.5
    if fit_weight:
        # The intercept absorbs the normalization of both source acquisitions.
        x = np.log2(first[training] / second[training])
        y = np.log2(deposited[training] / second[training])
        centered = x - x.mean()
        denominator = centered @ centered
        if denominator < 1e-18:
            return None
        weight = float(centered @ (y - y.mean()) / denominator)
        if not 0.05 <= weight <= 0.95:
            return None
    combined = np.exp2(weight * np.log2(first[valid]) + (1 - weight) * np.log2(second[valid]))
    scale = float(np.median(deposited[training] / combined[occupied[valid]]))
    error = float(np.max(np.abs(scale * combined / deposited[valid] - 1)))
    return {"weight_first": weight, "scale": scale, "max_relative_error": error}


def evaluate(candidates, deposited, occupied):
    modes = {
        mode: {"measurable_pairs": 0, "minimum_error": None, "matches": [], "incorrect_maps_matched": 0}
        for mode in ("equal_weight", "fitted_weight")
    }
    for first, second in combinations(candidates, 2):
        for shift in range(int(occupied.sum())):
            channels = np.arange(len(occupied))
            channels[occupied] = np.roll(channels[occupied], shift)
            for mode, summary in modes.items():
                fit = pair_discrepancy(
                    first["raw"][channels],
                    second["raw"][channels],
                    deposited,
                    occupied,
                    fit_weight=mode == "fitted_weight",
                )
                if fit is None:
                    continue
                error = fit["max_relative_error"]
                if shift:
                    summary["incorrect_maps_matched"] += int(error <= 1e-5)
                    continue
                summary["measurable_pairs"] += 1
                current = summary["minimum_error"]
                summary["minimum_error"] = error if current is None else min(current, error)
                if error <= 1e-5:
                    summary["matches"].append(dict(first=first["key"], second=second["key"], **fit))
    return modes


def audit(root, metadata, matrix, fractions):
    project = Path(__file__).resolve().parents[1]
    assay = json.loads(
        checked(
            project / "results/myc_mclean_tmt_24h.json",
            "b571ed586ba15d70fe2a553beac86bbb0db5b8bd8810939ef04bf22b30ace3b8",
        )
    )
    labels, occupied, reference = source_rows(metadata, matrix, assay)
    directories = {n: root / f"fraction{n}" for n in fractions}
    calibrated = calibrate(directories)
    sequence_labels = {seq.replace("I", "L"): seq for seq in reference}
    query = defaultdict(dict)
    for (fraction, scan), row in calibrated[0].items():
        seq = sequence_labels.get(row["plain_peptide"].replace("I", "L"))
        if (
            seq
            and not is_decoy(row)
            and int(row["protein_count"]) == 1
            and protein_ids(row) == {"sp|P01106|MYC_HUMAN"}
        ):
            query[fraction][scan] = seq
    candidates = defaultdict(list)
    for n, directory in directories.items():
        if n not in query:
            continue
        with gzip.open(directory / "reporter-scans.jsonl.gz", "rt") as source:
            for record in map(json.loads, source):
                scan = record["scan"]
                seq = query[n].get(scan)
                if seq and compatible_precursors(record["reported_mz"], record["charge"], seq):
                    candidates[seq].append(
                        dict(
                            key=[n, scan],
                            identity=search_identity(calibrated, (n, scan), seq),
                            raw=np.array([record["reporters"][ch] for ch in labels]),
                        )
                    )
    rows = {}
    for seq, source in reference.items():
        entries = candidates[seq]
        rows[seq] = dict(
            candidates=[{"key": r["key"], "sequence_evidence": r["identity"]} for r in entries],
            possible_pairs=len(entries) * (len(entries) - 1) // 2,
            comparisons=evaluate(entries, source, occupied),
        )
    return dict(fractions=fractions, strict_correspondence=1e-5, wrong_channel_maps=11, peptides=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "metadata", "matrix", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--fractions", type=int, nargs="+", default=list(range(1, 25)))
    args = cli.parse_args()
    if len(set(args.fractions)) != len(args.fractions) or any(n < 1 or n > 24 for n in args.fractions):
        cli.error("Fractions must be unique integers between 1 and 24")
    report = audit(args.root, args.metadata, args.matrix, sorted(args.fractions))
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
