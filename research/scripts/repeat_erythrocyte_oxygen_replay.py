"""Re-read released optical saturation from native workbooks and check every rank."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def physical_saturations(native):
    readings = {}
    for site, first in (("Davis", 2), ("Istanbul", 4)):
        book = load_workbook(native / f"{site}.xlsx", data_only=True, read_only=True)
        try:
            # Use original participant and exam identities independently of the
            # published roster's mapping of a person to worksheet coordinates.
            for index, row in enumerate(
                book.worksheets[0].iter_rows(
                    min_row=first,
                    max_col=19 if site == "Davis" else 46,
                    values_only=True,
                ),
                first,
            ):
                if row[0] is None:
                    continue
                person = str(row[0])
                if site == "Davis":
                    sample_person, ordinal = str(row[8]).split("-")
                    if sample_person != person:
                        raise ValueError(f"{site} native identity mismatch at {index}")
                    outputs = [(int(ordinal), "S", row[18])]
                else:
                    outputs = zip(
                        (1, 2, 3), ("AR", "AS", "AT"), row[43:46], strict=True
                    )
                for ordinal, column, value in outputs:
                    key = f"{site}/{person}/{ordinal}"
                    if key in readings:
                        raise ValueError(f"Duplicated physical specimen {key}")
                    try:
                        saturation = float(value)
                    except (ValueError, TypeError):
                        saturation = np.nan
                    readings[key] = (
                        f"{column}{index}",
                        saturation if 0 <= saturation <= 100 else np.nan,
                    )
        finally:
            book.close()
    return readings


def subject_mae(forecasts, observed, people):
    # Compute independent subject weights before taking one matrix product.
    _, coded, frequency = np.unique(people, return_inverse=True, return_counts=True)
    weights = 1 / (frequency[coded] * len(frequency))
    return np.abs(forecasts - np.asarray(observed)) @ weights


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def replay(source, model, auth):
    receipt = json.loads((source / "held_receipt.json").read_text())
    if receipt["joint_sha256"] != auth or sha(model / "joint_seal.json") != auth:
        raise ValueError(
            "Both numerical fields and original physical release are required"
        )
    if sha(source / "held.csv") != receipt["held_sha256"]:
        raise ValueError("Changed original outcome projection")
    issue = json.loads((model / "joint_seal.json").read_text())
    registry = json.loads((source / "source_registry.json").read_text())
    if sha(source / "source_registry.json") != issue["source_registry_sha256"]:
        raise ValueError("Changed physical source register")
    for site in ("Davis", "Istanbul"):
        name = f"native/{site}.xlsx"
        if sha(source / name) != registry["files"][name]:
            raise ValueError(f"Changed original workbook {site}")
    readings = physical_saturations(source / "native")
    roster = {r["id"]: r for r in csv_rows(source / "roster.csv")}
    released = csv_rows(source / "held.csv")
    references = csv_rows(source / "references.csv")
    if {r["id"] for r in references + released} != set(roster):
        raise ValueError(
            "Original observations no longer cover the issued eligible roster"
        )
    for row in references + released:
        address, raw = readings[row["id"]]
        if address != row["native_target"]:
            raise ValueError(f"Different physical cell for {row['id']}")
        np.testing.assert_allclose(
            raw, float(row["measured_so2"] or "nan"), atol=1e-12, rtol=0, equal_nan=True
        )
    scores = json.loads((model / "scores.json").read_text())
    if (
        scores["joint_sha256"] != auth
        or scores["held_sha256"] != receipt["held_sha256"]
    ):
        raise ValueError("Published scores belong to a different experiment")
    maximum = 0.0
    reports = {}
    for domain, bank_path in issue["banks"].items():
        if sha(model / bank_path) != issue["files"][bank_path]:
            raise ValueError("Changed issued forecast field")
        with np.load(model / bank_path, allow_pickle=False) as bank:
            ids = bank["ids"].tolist()
            names = bank["names"].tolist()
            predictions = bank["values"]
        expected = [
            r["id"]
            for r in released
            if domain == "uncalibrated" or roster[r["id"]]["role"] != "unpaired"
        ]
        if ids != expected:
            raise ValueError(
                "Issued specimens differ from both independently reconstructed roles"
            )
        for site in ("Davis", "Istanbul"):
            keep = np.array(
                [roster[i]["site"] == site and np.isfinite(readings[i][1]) for i in ids]
            )
            selected = np.asarray(ids)[keep]
            people = [roster[k]["person"] for k in selected]
            errors = subject_mae(
                predictions[:, keep], [readings[k][1] for k in selected], people
            )
            published = scores["domains"][domain]["sites"][site]
            original = dict(published["ranking"])
            np.testing.assert_allclose(
                errors, [original[n] for n in names], atol=1e-10, rtol=0
            )
            maximum = max(
                maximum, max(abs(errors[j] - original[n]) for j, n in enumerate(names))
            )
            nominee = names.index(issue["nominees"][domain])
            rank = 1 + np.count_nonzero(errors < errors[nominee] - 1e-12)
            if (
                int(rank) != published["rank"]
                or len(set(people)) != published["participants"]
            ):
                raise ValueError(
                    "Independent participant-level ranking or denominator changed"
                )
            reports[f"{domain}/{site}"] = {
                "methods": len(names),
                "observed": len(people),
                "participants": len(set(people)),
                "rank": int(rank),
                "nominee_MAE": float(errors[nominee]),
            }
    return {
        "joint_sha256": auth,
        "held_sha256": receipt["held_sha256"],
        "verified_references": len(references),
        "verified_held_rows": len(released),
        "maximum_absolute_MAE_difference": maximum,
        "panels": reports,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("auth")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    output = replay(args.source, args.model, args.auth)
    (args.out or args.model / "independent_replay.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )
