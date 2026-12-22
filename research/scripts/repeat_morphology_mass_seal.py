"""Freeze every predicted cell and select the nominee using calibration dates only."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_dry_mass_source import digest
from repeat_morphology_mass_fit import read_projection
from repeat_morphology_mass_gate import check
from repeat_morphology_mass_models import balanced, reference_rows

TASKS = (
    "classical",
    "boosted",
    "tabicl",
    "tabdpt",
    "kumo_small",
    "kumo_medium",
    "kumo_large",
    "chronos2",
    "chronos3",
)
PHYSICAL = "classical/full/physical/full"
CANDIDATES = (
    PHYSICAL,
    "classical/full/hist_abs/residual",
    "boosted/full/lightgbm/residual",
    "tabicl/full/tabicl/residual/median",
    "physical_half_lightgbm",
    "physical_half_tabicl",
)


def seal(root, source):
    frame, _, y, train, test = read_projection(root)
    if digest(root / "issued.csv") != digest(source / "issued.csv") or digest(
        root / "calibration_outcomes.csv"
    ) != digest(source / "calibration_outcomes.csv"):
        raise ValueError("Unregistered training or enrollment source")
    ids = frame.track_id.to_numpy(str)
    fit = {}
    oof = {}
    for task in TASKS:
        with np.load(root / "parts" / f"{task}.npz", allow_pickle=False) as b:
            if b["ids"].tolist() != ids[test].tolist():
                raise ValueError(f"{task} test roster mismatch")
            fit.update(
                {
                    f"{task}/{n}": b["values"][:, j]
                    for j, n in enumerate(b["names"].tolist())
                }
            )
            if "oof_names" in b:
                if b["train_ids"].tolist() != ids[train].tolist():
                    raise ValueError(f"{task} training roster mismatch")
                oof.update(
                    {
                        f"{task}/{n}": b["oof"][:, j]
                        for j, n in enumerate(b["oof_names"].tolist())
                    }
                )
    for bank in (fit, oof):
        bank["physical_half_lightgbm"] = 0.5 * (
            bank[PHYSICAL] + bank["boosted/full/lightgbm/direct"]
        )
        bank["physical_half_tabicl"] = 0.5 * (
            bank[PHYSICAL] + bank["tabicl/full/tabicl/direct/median"]
        )
    w = balanced(frame.iloc[train])
    errors = {
        c: float(np.average(abs(y[train] - oof[c]), weights=w)) for c in CANDIDATES
    }
    nominee = min(CANDIDATES, key=errors.get)
    names = sorted(fit)
    change = np.column_stack([fit[n] for n in names])
    early = frame.mass4.to_numpy()[test]
    pg = early[:, None] * np.exp2(change)
    check(ids[test].tolist(), ids[test].tolist(), names, change, pg, nominee, early)
    num = root / "f32_joint_numeric_seal.json"
    if num.exists():
        raise FileExistsError("Joint numeric field already frozen")
    with (root / "forecasts.part").open("wb") as stream:
        np.savez_compressed(stream, ids=ids[test], names=names, values=change, mass8=pg)
    (root / "forecasts.part").replace(root / "forecasts.npz")
    selected = {
        "order": CANDIDATES,
        "calendar_validation_errors": errors,
        "nominee": nominee,
        "physical_calibration_dates": sorted(set(frame.date.iloc[train])),
        "fitting_reference_ids": ids[reference_rows(frame, train)].tolist(),
        "recorded_calibration_cells": len(train),
        "source_calibration_sha256": digest(root / "calibration_outcomes.csv"),
    }
    (root / "selection.json").write_text(
        json.dumps(selected, indent=2, sort_keys=True) + "\n"
    )
    files = {
        s: digest(root / s)
        for s in ["forecasts.npz", "selection.json", "numerical_protocol.md"]
    }
    provenance = {f.name: digest(f) for f in (root / "repro/issuing_code").glob("*.py")}
    if not provenance:
        raise ValueError("Missing frozen issuing code")
    sealdata = {
        "family": 32,
        "forecast": "forecasts.npz",
        "sites": ["Utah", "York"],
        "nominee": nominee,
        "source_registry_sha256": digest(source / "registry.json"),
        "issued_sha256": digest(source / "issued.csv"),
        "enrollment_sha256": digest(source / "enrollment.json"),
        "parts": {t: digest(root / "parts" / f"{t}.npz") for t in TASKS},
        "code_sha256": provenance,
        "files": files,
    }
    num.write_text(json.dumps(sealdata, indent=2, sort_keys=True) + "\n")
    print(digest(num), nominee, len(test), len(names), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    a = p.parse_args()
    seal(a.root, a.source)
