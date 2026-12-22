"""Seal two independent forecast banks and evaluate held single-library effects by patient."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from threadpoolctl import threadpool_limits

from organoid_adherent_transfer import MATRIX_URL, download
from organoid_recipient_calibration_score import weighted_correlation
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from pancrispr_landmark_score import ranking
from pancrispr_reserve import AVANA
from pancrispr_reserve_score import checked

CANDIDATE = "library_nested_selected"
PRIMARY = "2026-12-05-pancrispr-landmark"


def write(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def prediction_rows(file):
    """Decompress one method at a time, keeping RAM independent of the number of methods."""
    with np.load(file) as meta:
        names = meta["methods"].tolist()
    with zipfile.ZipFile(file) as archive, archive.open("forecasts.npy") as stream:
        version = np.lib.format.read_magic(stream)
        if version != (1, 0):
            raise ValueError("Unsupported NPY header version")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if len(shape) != 3 or shape[0] != len(names) or len(set(names)) != len(names):
            raise ValueError("Invalid method axis")
        if fortran or dtype.kind != "f":
            raise ValueError("Expected C-order numeric forecast bank")
        size = shape[1] * shape[2] * dtype.itemsize
        for name in names:
            yield name, np.frombuffer(stream.read(size), dtype=dtype).reshape(shape[1:])
        if stream.read(1):
            raise ValueError("Trailing bytes after forecasts")


def bootstrap_weights(n, draws=10000):
    indices = np.random.default_rng(81572).integers(0, n, (draws, n))
    return np.array([np.bincount(row, minlength=n) for row in indices]) / n


def lock(root, banks):
    folder = root / "analyses" / AVANA
    dest = folder / "joint_seal.json"
    if dest.exists():
        raise FileExistsError("Forecasts already frozen")
    qhash = checked(folder / "inputs.npz", folder / "pilot_seal.json", "input_sha256")
    with (
        np.load(folder / "inputs.npz") as q,
        np.load(root / "analyses" / PRIMARY / "global_forecasts.npz") as old,
    ):
        ids, pilot, patients, genes = q["ids"], q["pilot"], q["patients"], old["genes"]
    original = genes.copy()
    ref = json.loads((folder / "refit_training.json").read_text())
    if set(patients) & set(ref["training_patients"]) or not set(patients) <= set(
        ref["historical_excluded_patients"]
    ):
        raise ValueError("Historical donor exclusion failed")
    if len(set(patients)) != len(ids) or set(pilot) & set(genes):
        raise ValueError("Invalid cohort or target panel")
    checked(
        folder / "refit_training.json",
        folder / "roster_seal.json",
        "refit_training_sha256",
    )
    sources = []
    names = []
    for path, seal in banks:
        sha = checked(path, seal, "forecast_sha256")
        with np.load(path) as bank:
            np.testing.assert_equal(bank["ids"], ids)
            covered = (
                bank["genes"][bank["eligible"]]
                if "eligible" in bank.files
                else bank["genes"]
            )
            genes = genes[np.isin(genes, covered)]
            names.extend(bank["methods"].tolist())
        sources.append(
            dict(
                path=str(path.relative_to(root)),
                seal=str(seal.relative_to(root)),
                sha256=sha,
                seal_sha256=digest(seal),
            )
        )
    required = {
        CANDIDATE,
        "library_weights_separate",
        "library_weights_half",
        "library_weights_shared",
        "symmetric_unrestricted_fitted",
        "project__both_shifts",
    }
    if not required <= set(names) or len(set(names)) != len(names) or len(genes) == 0:
        raise ValueError("Incomplete or overlapping comparison families")
    write(
        dest,
        dict(
            utc=datetime.now(timezone.utc).isoformat(),
            input_sha256=qhash,
            roster_seal_sha256=digest(folder / "roster_seal.json"),
            banks=sources,
            genes=original.tolist(),
            primary_genes=genes.tolist(),
            candidate=CANDIDATE,
            patients=len(ids),
            methods=len(names),
        ),
    )


def acquire(root):
    folder = root / "analyses" / AVANA
    if (folder / "held.npz").exists():
        raise FileExistsError("Outcomes already stored")
    receipt = json.loads((folder / "joint_seal.json").read_text())
    for source in receipt["banks"]:
        if (
            digest(root / source["path"]) != source["sha256"]
            or digest(root / source["seal"]) != source["seal_sha256"]
        ):
            raise ValueError("Forecast bank changed since registration")
    if digest(folder / "inputs.npz") != receipt["input_sha256"]:
        raise ValueError("Pilot file changed")
    with np.load(folder / "inputs.npz") as inp:
        ids = inp["ids"]
    genes = receipt["genes"]
    raw = root / "source-archives" / AVANA / "nonlandmark-official-responses"
    blocks, manifests = [], {}
    for start in range(0, len(ids), 40):
        part = raw / f"batch-{start:04d}"
        blocks.append(
            download(
                part,
                ids[start : start + 40].tolist(),
                [{"id": g} for g in genes],
                MATRIX_URL,
            )
        )
        manifests[part.name] = digest(part / "requests.json")
    dest = folder / "held.npz"
    np.savez_compressed(dest, ids=ids, genes=genes, observed=np.vstack(blocks))
    write(
        folder / "held_receipt.json",
        dict(
            utc=datetime.now(timezone.utc).isoformat(),
            sha256=digest(dest),
            joint_sha256=digest(folder / "joint_seal.json"),
            official_request_manifests=manifests,
        ),
    )


def score(root):
    folder = root / "analyses" / AVANA
    checked(folder / "held.npz", folder / "held_receipt.json", "sha256")
    checked(folder / "joint_seal.json", folder / "held_receipt.json", "joint_sha256")
    seal = json.loads((folder / "joint_seal.json").read_text())
    with np.load(folder / "held.npz") as obs, np.load(folder / "inputs.npz") as q:
        np.testing.assert_equal(obs["ids"], q["ids"])
        y, genes, ids, tissue = obs["observed"], obs["genes"], obs["ids"], q["tissues"]
    full_y, full_genes = y, genes
    genes = np.array(seal["primary_genes"])
    y = full_y[:, axis_map(full_genes, genes)]
    sensitivity = {}
    if not np.all(np.isfinite(y).any(axis=1)):
        raise ValueError("Empty donor outcome")
    weights = bootstrap_weights(len(y))
    metrics = {}
    diagnostics = {}
    for source in seal["banks"]:
        path = root / source["path"]
        if digest(path) != source["sha256"]:
            raise ValueError("Changed forecasts")
        with np.load(path) as bank:
            np.testing.assert_equal(ids, bank["ids"])
            g = axis_map(bank["genes"], genes)
            full_axis = (
                axis_map(bank["genes"], full_genes)
                if set(full_genes) <= set(bank["genes"])
                else None
            )
        for name, pred in prediction_rows(path):
            p = pred[:, g].astype(float)
            if not np.isfinite(p).all():
                raise ValueError("Nonfinite forecast on common genes")
            loss = np.nanmean(np.abs(y - p), axis=1)
            if full_axis is not None:
                full_pred = pred[:, full_axis].astype(float)
                if np.isfinite(full_pred).all():
                    sensitivity[name] = float(
                        np.nanmean(np.abs(full_y - full_pred), axis=1).mean()
                    )
            tissue_means = {
                t: float(loss[tissue == t].mean()) for t in np.unique(tissue)
            }
            metrics[name] = dict(
                forecast_sha256=hashlib.sha256(
                    np.ascontiguousarray(pred[:, g]).tobytes()
                ).hexdigest(),
                mae=float(loss.mean()),
                by_donor=loss.tolist(),
                equal_tissue=float(np.mean(list(tissue_means.values()))),
                tissue=tissue_means,
            )
    rivals = [
        n
        for n in metrics
        if n != CANDIDATE and not n.startswith("symmetric_replayed_project")
    ]
    families = {
        "all": rivals,
        "distinct predictions": [
            n
            for n in rivals
            if metrics[n]["forecast_sha256"] != metrics[CANDIDATE]["forecast_sha256"]
        ],
        "modern": [
            n
            for n in rivals
            if n.startswith(("refit_published_RF", "symmetric_modern_RF"))
        ],
        "published": [
            n for n in rivals if n.startswith(("goloco_", "symmetric_authored"))
        ],
        "fixed translation": ["project__both_shifts"],
        "combined": ["symmetric_unrestricted_fitted"],
        "shared": ["library_weights_shared"],
        "half": ["library_weights_half"],
        "separate": ["library_weights_separate"],
    }
    names = [CANDIDATE, *rivals]
    losses = np.array([metrics[n]["by_donor"] for n in names])
    sample = weights @ losses.T
    result = {}
    for family, members in families.items():
        indexes = [names.index(n) for n in members]
        best = min(members, key=lambda n: metrics[n]["mae"])
        delta = np.array(metrics[best]["by_donor"]) - losses[0]
        result[family] = dict(
            best=best,
            mae=metrics[best]["mae"],
            gain=float(delta.mean()),
            ci95=np.quantile(
                sample[:, indexes].min(1) - sample[:, 0], [0.025, 0.975]
            ).tolist(),
            donor_wins=int((delta > 0).sum()),
        )
    # Rank and within-tissue endpoints are secondary diagnostics for the selected method
    # and the strongest model in each registered comparison family.
    selected = {CANDIDATE, *(v["best"] for v in result.values())}
    for source in seal["banks"]:
        path = root / source["path"]
        with np.load(path) as bank:
            g = axis_map(bank["genes"], genes)
        for name, pred in prediction_rows(path):
            if name in selected:
                p = pred[:, g].astype(float)
                rho, top, hits = ranking(y, p)
                diagnostics[name] = dict(
                    rank_correlation=rho,
                    top100_matches=top,
                    top100_depleted=hits,
                    within_tissue=float(
                        weighted_correlation(y, p, tissue, np.ones((1, len(y))))[0]
                    ),
                )
    omitted = {}
    for t in np.unique(tissue):
        m = tissue != t
        best = min(rivals, key=lambda n: np.mean(np.asarray(metrics[n]["by_donor"])[m]))
        omitted[t] = dict(
            best=best,
            gain=float(
                np.mean(np.asarray(metrics[best]["by_donor"])[m] - losses[0, m])
            ),
        )
    write(
        folder / "scores.json",
        dict(
            candidate=CANDIDATE,
            patients=len(y),
            genes=len(genes),
            measured=int(np.isfinite(y).sum()),
            ids=ids.tolist(),
            tissues=tissue.tolist(),
            comparisons=result,
            metrics=metrics,
            diagnostics=diagnostics,
            omit_tissue=omitted,
            original_panel=dict(
                genes=len(full_genes),
                measured=int(np.isfinite(full_y).sum()),
                mae=sensitivity,
            ),
            ranking=sorted(names, key=lambda n: metrics[n]["mae"]),
            joint_seal_sha256=digest(folder / "joint_seal.json"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "acquire", "score"])
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--bank", nargs=2, type=Path, action="append", metavar=("FORECASTS", "SEAL")
    )
    args = parser.parse_args()
    with threadpool_limits(3):
        if args.stage == "lock":
            if not args.bank or len(args.bank) != 2:
                parser.error("supply both independently sealed banks")
            lock(args.root, args.bank)
        else:
            {"acquire": acquire, "score": score}[args.stage](args.root)
