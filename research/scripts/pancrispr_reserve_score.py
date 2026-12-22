"""Score the additional patients only after both magnitude and rare-dependency banks are frozen."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from organoid_adherent_transfer import MATRIX_URL, download
from organoid_recipient_calibration_score import weighted_correlation
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from organoid_weke_score import paired
from pancrispr_landmark_data import STUDY as PRIMARY
from pancrispr_landmark_score import ranking
from pancrispr_reserve import STUDY

CANDIDATE = "symmetric_unrestricted_fitted"


def checked(file, receipt, key):
    expected = json.loads(receipt.read_text())[key]
    if digest(file) != expected:
        raise ValueError("Frozen data changed: " + file.name)
    return expected


def acquire(root, bank_path, bank_seal):
    study = root / "analyses" / STUDY
    if (study / "held.npz").exists():
        raise FileExistsError("Outcomes already stored")
    sources = root / "source-archives" / STUDY
    magnitude = checked(bank_path, bank_seal, "forecast_sha256")
    rare_dir = root / "analyses/2026-12-05-pancrispr-rare-head"
    rare_file = rare_dir / (STUDY + ".npz")
    rare_seal = rare_file.with_suffix(".json")
    rare = checked(rare_file, rare_seal, "forecast_sha256")
    query = checked(study / "inputs.npz", study / "pilot_seal.json", "input_sha256")
    if query != json.loads(rare_seal.read_text())["input_sha256"]:
        raise ValueError("Different rare model inputs")
    previous = root / "analyses" / PRIMARY
    checked(
        previous / "global_forecasts.npz",
        previous / "global_seal.json",
        "forecast_sha256",
    )
    with (
        np.load(bank_path) as bank,
        np.load(study / "inputs.npz") as inp,
        np.load(previous / "global_forecasts.npz") as prior,
        np.load(rare_file) as other,
    ):
        ids = inp["ids"]
        genes = prior["genes"]
        for values in (bank["ids"], other["ids"]):
            np.testing.assert_array_equal(values, ids)
        if (
            set(genes) & set(inp["pilot"])
            or not set(genes) <= set(bank["genes"][bank["eligible"]])
            or not set(genes) <= set(other["genes"])
        ):
            raise ValueError("Pilot and common outcome axes are inconsistent")
        if CANDIDATE not in bank["methods"] or len(set(bank["methods"])) != len(
            bank["methods"]
        ):
            raise ValueError("Missing candidate or duplicated names")
    lock = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        magnitude_sha256=magnitude,
        rare_sha256=rare,
        query_sha256=query,
        genes=len(genes),
        patients=len(ids),
        sources=[str(bank_path.relative_to(root)), str(rare_file.relative_to(root))],
    )
    (study / "joint_seal.json").write_text(json.dumps(lock, indent=2) + "\n")
    observed = download(
        sources / "nonlandmark-official-responses",
        ids.tolist(),
        [{"id": i} for i in genes],
        MATRIX_URL,
    )
    dest = study / "held.npz"
    np.savez_compressed(dest, genes=genes, ids=ids, observed=observed)
    receipt = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        sha256=digest(dest),
        joint_sha256=digest(study / "joint_seal.json"),
        request_manifest_sha256=digest(
            sources / "nonlandmark-official-responses/requests.json"
        ),
    )
    (study / "held_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


def cohort_metrics(y, tissue, methods, forecasts):
    losses = {}
    metrics = {}
    w = np.ones((1, len(y)))
    for name, p in zip(methods, forecasts):
        p = p.astype(float)
        if p.shape != y.shape or not np.isfinite(p).all():
            raise ValueError("Invalid prediction " + name)
        loss = np.nanmean(np.abs(y - p), axis=1)
        losses[name] = loss
        rho, top, hits = ranking(y, p)
        metrics[name] = dict(
            mae=float(loss.mean()),
            by_donor=loss.tolist(),
            rank_correlation=rho,
            top100_matches=top,
            top100_depleted=hits,
            within_tissue=(
                float(weighted_correlation(y, p, tissue, w)[0])
                if len(set(tissue)) < len(tissue)
                else None
            ),
        )
    # Replayed historical mixtures are implementation cross-checks of existing
    # entries in the original bank and are excluded from competitor counts.
    rivals = [
        n
        for n in methods
        if n != CANDIDATE and not n.startswith("symmetric_replayed_project")
    ]
    groups = {
        "all alternatives": rivals,
        "published forest family": [
            n for n in rivals if n.startswith(("goloco_", "symmetric_authored"))
        ],
        "modern forest family": [
            n
            for n in rivals
            if n.startswith(("refit_published_RF", "symmetric_modern_RF"))
        ],
        "original control model": ["control_fitted"],
        "pooled combination": ["symmetric_unrestricted_pooled"],
    }
    comparison = {}
    rng = np.random.default_rng(81572)
    draws = rng.integers(0, len(y), (10000, len(y)))
    for label, group in groups.items():
        best = min(group, key=lambda n: metrics[n]["mae"])
        entry = dict(
            best=best,
            mae=metrics[best]["mae"],
            gain=metrics[best]["mae"] - metrics[CANDIDATE]["mae"],
            donor_wins=int((losses[CANDIDATE] < losses[best]).sum()),
        )
        if len(y) > 1:
            entry["ci95"] = paired(
                losses[CANDIDATE], np.array([losses[n] for n in group]), draws
            )["ci95"]
        comparison[label] = entry
    return dict(
        patients=len(y),
        genes=y.shape[1],
        measured=int(np.isfinite(y).sum()),
        metrics=metrics,
        comparisons=comparison,
        ranking=sorted([CANDIDATE, *rivals], key=lambda n: metrics[n]["mae"]),
    )


def score(root):
    study = root / "analyses" / STUDY
    lock = json.loads((study / "joint_seal.json").read_text())
    checked(study / "held.npz", study / "held_receipt.json", "sha256")
    checked(study / "joint_seal.json", study / "held_receipt.json", "joint_sha256")
    path = root / lock["sources"][0]
    if (
        digest(path) != lock["magnitude_sha256"]
        or digest(study / "inputs.npz") != lock["query_sha256"]
    ):
        raise ValueError("Changed forecast or inputs")
    with (
        np.load(path) as bank,
        np.load(study / "inputs.npz") as inp,
        np.load(study / "held.npz") as obs,
    ):
        np.testing.assert_array_equal(bank["ids"], obs["ids"])
        np.testing.assert_array_equal(inp["ids"], obs["ids"])
        pos = axis_map(bank["genes"], obs["genes"])
        p = bank["forecasts"][:, :, pos]
        groups = {"primary": inp["primary"], "engineered": ~inp["primary"]}
        records = {}
        for label, mask in groups.items():
            if mask.any():
                records[label] = cohort_metrics(
                    obs["observed"][mask],
                    inp["tissues"][mask],
                    bank["methods"],
                    p[:, mask],
                )
                records[label]["ids"] = inp["ids"][mask].tolist()
                records[label]["tissues"] = inp["tissues"][mask].tolist()
    report = dict(joint_seal_sha256=digest(study / "joint_seal.json"), groups=records)
    (study / "scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["acquire", "score"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--receipt", type=Path)
    opt = parser.parse_args()
    with threadpool_limits(3):
        if opt.stage == "score":
            score(opt.root)
        else:
            acquire(opt.root, opt.bank, opt.receipt)
