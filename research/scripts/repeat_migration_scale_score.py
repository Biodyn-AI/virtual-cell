"""Seal every landmark and readout before extracting a later displacement or ranking a method."""

import argparse, json
from pathlib import Path
import numpy as np
from repeat_migration_nuclear_scale import raw_rows, checked_geometry
from repeat_migration_study import digest, score, write

ENDPOINTS = ("body", "nucleus")
PHASES = ("original", "later")


def check(folder, manifest):
    for relative, expected in manifest.items():
        if digest(folder / relative) != expected:
            raise ValueError(f"Scientific file changed: {relative}")


def seal_all(folder):
    members = ["early.npz", "histories.json", "frozen_plan.md", "early_sha256sums"]
    for endpoint in ENDPOINTS:
        issued = folder / f"{endpoint}_issued.npz"
        members.append(issued.name)
        with np.load(issued) as z:
            names = z["methods"].tolist()
            if len(set(names)) != len(names) or names.count("pathway_coupling") != 1:
                raise ValueError("Ambiguous competitor")
            for phase, name in enumerate(PHASES):
                case = folder / f"{endpoint}_{name}"
                case.mkdir(exist_ok=True)
                payload = {"methods": z["methods"], "parameters": z["parameters"]}
                for lab in (2, 3):
                    keep = z[f"phase{lab}"] == phase
                    payload[f"ids{lab}"] = z[f"ids{lab}"][keep]
                    payload[f"pred{lab}"] = z[f"pred{lab}"][keep]
                    if not np.isfinite(payload[f"pred{lab}"]).all():
                        raise ValueError("Nonfinite issued forecast")
                np.savez_compressed(case / "forecasts.npz", **payload)
                write(
                    case / "seal.json",
                    {"forecasts.npz": digest(case / "forecasts.npz")},
                )
                members.extend([f"{case.name}/forecasts.npz", f"{case.name}/seal.json"])
    seal = {n: digest(folder / n) for n in members}
    path = folder / "four_issue_seal.json"
    if path.exists() and json.loads(path.read_bytes()) != seal:
        raise ValueError("Different issued predictions")
    write(path, seal)


def targets(source, requested):
    endpoints = {
        (*tuple(i[:6]), int(i[6]) + offset) for i in requested for offset in (0, 3)
    }
    times = {
        (*tuple(i[:6]), int(i[6]) + offset) for i in requested for offset in (1, 2)
    }
    centers = {}
    observed = set()
    for key, t, raw in raw_rows(source):
        address = (*key, t)
        if address in endpoints:
            centers[address] = np.asarray(checked_geometry(raw, 4))
        if address in times:
            observed.add(address)
    displacement = []
    for i in requested:
        track = tuple(i[:6])
        t = int(i[6])
        origin = centers[(*track, t)]
        future = centers.get((*track, t + 3))
        if (
            future is None
            or (*track, t + 1) not in observed
            or (*track, t + 2) not in observed
        ):
            displacement.append(np.full(4, np.nan))
        else:
            delta = future - origin
            for ax in (0, 2):
                if not np.isfinite(delta[ax : ax + 2]).all():
                    delta[ax : ax + 2] = np.nan
            displacement.append(delta)
    return np.asarray(displacement)


def evaluate(source, folder):
    registered = json.loads((folder / "four_issue_seal.json").read_bytes())
    check(folder, registered)
    # A verified forward-only archive must be available before numerical truth extraction.
    if not (folder / "forecast_recovery.json").is_file():
        raise ValueError("Missing signed forecast recovery")
    held = {}
    with (
        np.load(folder / "body_issued.npz") as f,
        np.load(folder / "nucleus_issued.npz") as n,
    ):
        for lab in (2, 3):
            ids = f[f"ids{lab}"]
            if not np.array_equal(ids, n[f"ids{lab}"]):
                raise ValueError("Different readout keys")
            held[lab] = targets(source / f"geometry_lab{lab}.tsv.gz", ids)
    for endpoint, axis in zip(ENDPOINTS, (0, 2)):
        old = source / ("nucleus" if endpoint == "nucleus" else ".")
        with (
            np.load(folder / f"{endpoint}_issued.npz") as z,
            np.load(old / "truth.npz") as archived,
        ):
            for phase, name in enumerate(PHASES):
                case = folder / f"{endpoint}_{name}"
                truth = {}
                for lab in (2, 3):
                    keep = z[f"phase{lab}"] == phase
                    ids = z[f"ids{lab}"][keep]
                    y = held[lab][keep, axis : axis + 2]
                    if phase == 0 and not (
                        np.array_equal(ids, archived[f"ids{lab}"])
                        and np.array_equal(y, archived[f"y{lab}"], equal_nan=True)
                    ):
                        raise ValueError("Historical targets do not replay")
                    truth[f"ids{lab}"] = ids
                    truth[f"y{lab}"] = y
                np.savez_compressed(case / "truth.npz", **truth)
                score(case)
                # Reuse the complete original hierarchy and bootstrap; all family members enter its competitor set.
                report = json.loads((case / "scores.json").read_bytes())
                for r in report.values():
                    all_methods = list(r["errors"])
                    idx = all_methods.index("pathway_coupling")
                    # Preserve numeric acquisition order as written by the original batch-score function.
                    batches = np.stack(
                        [
                            [row[k] for k in all_methods]
                            for row in r["batch_errors"].values()
                        ]
                    )
                    rng = np.random.default_rng(94571)
                    draws = batches[
                        rng.integers(len(batches), size=(12000, len(batches)))
                    ].mean(axis=1)
                    r["rank"] = 1 + sum(
                        v < r["errors"]["pathway_coupling"]
                        for v in r["errors"].values()
                    )
                    r["comparators"] = len(all_methods) - 1
                    r["fixed_contrasts"] = {}
                    for k in (
                        "original_pathway_coupling",
                        "original_without_morphology",
                        "scaled_without_morphology",
                    ):
                        others = all_methods.index(k)
                        delta = draws[:, others] - draws[:, idx]
                        r["fixed_contrasts"][k] = {
                            "gain": r["errors"][k] - r["errors"]["pathway_coupling"],
                            "ci": np.quantile(delta, [0.025, 0.975]).tolist(),
                        }
                write(case / "scores.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["seal", "score"])
    p.add_argument("folder", type=Path)
    p.add_argument("--source", type=Path)
    a = p.parse_args()
    if a.stage == "seal":
        seal_all(a.folder)
    else:
        evaluate(a.source, a.folder)
