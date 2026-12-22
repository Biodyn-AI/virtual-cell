"""Reconstruct raw Avana inputs and targets, and independently verify every held patient MAE."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import numpy as np
from pancrispr_avana_score import prediction_rows
from pancrispr_independent import archive_hash, official_matrix, read_json
from pancrispr_independent_score import best_gap
from pancrispr_reserve import AVANA


def release_rows(directory, ids, genes):
    rows = {}
    for folder in sorted(directory.glob("batch-*")):
        subset = read_json(folder / "requests.json")["samples"]
        matrix, _ = official_matrix(folder, subset, genes)
        if set(rows).intersection(subset):
            raise ValueError("Repeated screen in official batches")
        rows.update(zip(subset, matrix))
    if set(rows) != set(ids):
        raise ValueError("Screen identities disagree with official release")
    return np.stack([rows[s] for s in ids])


def run(root):
    folder = root / "analyses" / AVANA
    source = root / "source-archives" / AVANA
    record = read_json(folder / "scores.json")
    seal = read_json(folder / "joint_seal.json")
    outcome = read_json(folder / "held_receipt.json")
    if datetime.fromisoformat(seal["utc"]) > datetime.fromisoformat(outcome["utc"]):
        raise ValueError("Outcome receipt predates the forecasts")
    with np.load(folder / "inputs.npz") as inputs:
        ids = inputs["ids"]
        pilots = release_rows(source / "pilot-responses", ids, inputs["pilot"])
        np.testing.assert_equal(pilots.astype("f4"), inputs["fitness"])
    y = release_rows(source / "nonlandmark-official-responses", ids, seal["genes"])
    with np.load(folder / "held.npz") as held:
        np.testing.assert_equal(ids, held["ids"])
        np.testing.assert_equal(held["genes"], seal["genes"])
        np.testing.assert_equal(y, held["observed"])
    positions = {g: i for i, g in enumerate(seal["genes"])}
    targets = seal["primary_genes"]
    actual = y[:, [positions[g] for g in targets]]
    loss = {}
    maximum_error = 0.0
    retained = {}
    selected = {
        record["candidate"],
        *(r["best"] for r in record["comparisons"].values()),
        "median",
        "ridge_400",
        "control_fitted",
    }
    for bank in seal["banks"]:
        file = root / bank["path"]
        if archive_hash(file) != bank["sha256"]:
            raise ValueError("Bank checksum changed")
        with np.load(file) as meta:
            ind = {g: i for i, g in enumerate(meta["genes"])}
            np.testing.assert_equal(meta["ids"], ids)
            cols = [ind[g] for g in targets]
        for name, pred in prediction_rows(file):
            aligned = pred[:, cols]
            patient_errors = np.array(
                [
                    np.nanmean(np.abs(row - forecast))
                    for row, forecast in zip(actual, aligned)
                ]
            )
            difference = np.max(
                np.abs(patient_errors - record["metrics"][name]["by_donor"])
            )
            maximum_error = max(maximum_error, difference)
            loss[name] = patient_errors
            if name in selected:
                retained[name] = aligned
    if maximum_error > 1e-12 or set(retained) != selected:
        raise ValueError("Independent patient-level recovery differs")
    draws = np.random.default_rng(81572).integers(0, len(ids), (10000, len(ids)))
    competitors = [n for n in record["ranking"] if n != record["candidate"]]
    replay = best_gap(loss, record["candidate"], competitors, draws)
    np.testing.assert_allclose(
        replay["interval"], record["comparisons"]["all"]["ci95"], atol=1e-12, rtol=0
    )
    # This compact export contains selected frozen model rows for offline review.
    # It does not refit a method or change the full research archive.
    review = folder / "review_forecasts.npz"
    np.savez_compressed(
        review,
        ids=ids,
        genes=targets,
        methods=list(retained),
        values=np.stack(list(retained.values())),
    )
    report = dict(
        methods=len(loss),
        patients=len(ids),
        genes=len(targets),
        full_panel=len(seal["genes"]),
        all_official_batch_hashes_verified=True,
        finite_primary=int(np.isfinite(actual).sum()),
        maximum_patient_mae_difference=maximum_error,
        strongest_comparison=replay,
        review_forecast_sha256=archive_hash(review),
    )
    (folder / "independent_audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
