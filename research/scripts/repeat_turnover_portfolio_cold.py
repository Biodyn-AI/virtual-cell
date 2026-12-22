"""Recompute both published 24-hour score banks and physical checks from read-only recovered files."""

import argparse
import json
import math
from pathlib import Path

from repeat_dry_mass_score import immutable
from repeat_peptide_turnover_mixed_review import score as mixed_score
from repeat_peptide_turnover_time_review import score as time_score
from repeat_peptide_turnover_transfer_data import SITES, SOURCE
from repeat_peptide_turnover_transfer_score import score as peptide_score
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_score import score as original_score
from repeat_turnover_portfolio_review import site_review


def compare(first, second):
    if (
        isinstance(first, dict)
        and isinstance(second, dict)
        and first.keys() == second.keys()
    ):
        return max((compare(v, second[k]) for k, v in first.items()), default=0.0)
    if (
        isinstance(first, list)
        and isinstance(second, list)
        and len(first) == len(second)
    ):
        return max(
            (compare(a, b) for a, b in zip(first, second, strict=True)), default=0.0
        )
    if (
        type(first) is type(second)
        and isinstance(first, (str, bool, type(None)))
        and first == second
    ):
        return 0.0
    if type(first) in (float, int) and type(second) in (float, int):
        diff = abs(first - second)
        if math.isfinite(diff) and diff <= 1e-12:
            return diff
    raise ValueError(f"Different recovered value or score axis: {first!r} / {second!r}")


def staged(source, destination, excluded):
    destination.mkdir(parents=True, exist_ok=False)
    for p in source.iterdir():
        if p.name not in excluded and not p.name.startswith("._"):
            (destination / p.name).symlink_to(
                p.resolve(), target_is_directory=p.is_dir()
            )


def replay(original, peptide, output):
    # Stage only references. Scores are written to independent files; a previous
    # archived output never satisfies any step in a new recovery.
    reports = [original / "controls" / (s + "_all_budget_review.json") for s in SITES]
    for archived in (
        original / "scores.json",
        peptide / "mixed_budget_scores.json",
        *reports,
    ):
        if not archived.is_file():
            raise FileNotFoundError(f"Incomplete scientific archive: {archived}")
    narrow = output / SOURCE
    broad = output / "2026-12-07-repeat-peptide-turnover-transfer"
    staged(original, narrow, {"scores.json"})
    staged(
        peptide,
        broad,
        {"scores.json", "mixed_budget_scores.json", "historical_time_controls"},
    )
    sub = "historical_time_controls"
    staged(peptide / sub, broad / sub, {"combined_scores.json"})
    tasks = [
        (original_score, narrow, original, "scores.json"),
        (peptide_score, broad, peptide, "scores.json"),
        (time_score, broad, peptide, sub + "/combined_scores.json"),
        (mixed_score, broad, peptide, "mixed_budget_scores.json"),
    ]
    report = {}
    for scorer, root, reference, name in tasks:
        scorer(root)
        recovered = root / name
        archived = reference / name
        diff = compare(
            json.loads(archived.read_text()), json.loads(recovered.read_text())
        )
        key = str(recovered.relative_to(output))
        report[key] = {
            "archive_sha256": digest(archived),
            "recomputed_sha256": digest(recovered),
            "maximum_error": diff,
        }
        print(key, diff, flush=True)
    for s in SITES:
        record = site_review(narrow, broad, s, None)
        archived = original / "controls" / (s + "_all_budget_review.json")
        diff = compare(json.loads(archived.read_text()), record)
        report[s + "_physical"] = {
            "archive_sha256": digest(archived),
            "maximum_error": diff,
        }
        print(s, "independent physical reference", diff, flush=True)
    immutable(output / "cold_replay.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("peptide", type=Path)
    cli.add_argument("new_scratch", type=Path)
    a = cli.parse_args()
    replay(a.original, a.peptide, a.new_scratch)
