"""Reconstruct the original model's forecasts at both budgets and record applicable cultures."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dense_growth_phenopop import eligible_curves

BUDGETS = (8, 200)
COMPONENTS = ("one", "two", "bic")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_fit(curve, fit, budget):
    if (fit["id"], fit["control"], fit["budget"]) != (
        curve["id"],
        curve["control"],
        budget,
    ):
        raise ValueError("Native fit identity does not match registered culture")
    values = np.full((3, 2), np.nan)
    if "error" in fit:
        if fit["future"] != [None] * 3:
            raise ValueError("Failed fit unexpectedly includes forecasts")
        return values
    doses = np.array(curve["doses"], float)
    initial = np.asarray(curve["counts"][0], float)
    for i, size in enumerate((1, 2)):
        record = fit["native"][str(size)]
        if not record["finite"]:
            if fit["future"][i] is not None:
                raise ValueError("Invalid native parameters still issue predictions")
            continue
        p = record["parameters"]
        weights = [1] if size == 1 else [p[0], 1 - p[0]]
        estimate = np.zeros(2)
        for part, weight in enumerate(weights):
            begin = size - 1 + 4 * part
            alpha, remaining, potency, hill = p[begin : begin + 4]
            rate = alpha + np.log(
                remaining + (1 - remaining) / (1 + (doses / potency) ** hill)
            )
            estimate += weight * np.exp(72 * rate) * initial
        stored = np.asarray(fit["future"][i], float)
        if stored.shape != (2,) or not np.allclose(
            estimate, stored, atol=1e-8, rtol=2e-12
        ):
            raise ValueError("Forecast disagrees with fitted native parameters")
        values[i] = stored
    selected = fit["selected"] - 1
    if selected not in (0, 1) or fit["future"][2] != fit["future"][selected]:
        raise ValueError("Selected native BIC forecast disagrees with original fit")
    values[2] = values[selected]
    return values


def assemble_budget(groups, curves, fits, budget):
    ids = groups.group_id.tolist()
    pos = {k: i for i, k in enumerate(ids)}
    if len(pos) != len(ids):
        raise ValueError("Repeated registered group identity")
    counts = np.full((3, len(ids)), np.nan)
    controls = defaultdict(list)
    valid = np.zeros(3, dtype=int)
    errors = []
    for curve, fit in zip(curves, fits, strict=True):
        pair = verify_fit(curve, fit, budget)
        treated = pos[curve["id"]]
        vehicle = pos[curve["control"]]
        if not np.allclose(
            groups.count48.to_numpy()[[vehicle, treated]], curve["counts"][-1]
        ):
            raise ValueError("Different early count or receiving control")
        counts[:, treated] = pair[:, 1]
        controls[vehicle].append(pair[:, 0])
        valid += np.isfinite(pair[:, 1])
        if "error" in fit:
            errors.append({"id": curve["id"], "error": fit["error"]})
    for vehicle, forecasts in controls.items():
        for i, column in enumerate(np.stack(forecasts).T):
            good = column[np.isfinite(column)]
            if good.size:
                counts[i, vehicle] = np.median(good)
    deltas = np.log2(counts + 1) - np.log2(groups.count48.to_numpy() + 1)
    return (
        counts,
        deltas,
        {"valid_treated_per_method": valid.tolist(), "errors": errors},
    )


def assemble(folder, source):
    reg = source / "target_groups.csv"
    groups = pd.read_csv(reg, keep_default_na=False, float_precision="round_trip")
    curve_file = folder / "curve_inputs.json"
    curves = json.loads(curve_file.read_text())
    registered = eligible_curves(groups)
    if sorted(curves, key=lambda x: x["id"]) != sorted(
        registered, key=lambda x: x["id"]
    ):
        raise ValueError("Source and native input roster differ")
    info = {
        "registered": len(groups),
        "eligible_dose_curves": len(curves),
        "inputs_sha256": digest(curve_file),
        "group_registry_sha256": digest(reg),
        "budgets": {},
    }
    names, counts, values = [], [], []
    for budget in BUDGETS:
        files = [folder / f"fit_{budget}_{i:04d}.json" for i in range(len(curves))]
        if not all(p.is_file() for p in files):
            raise ValueError(f"Incomplete native optimization at {budget} starts")
        fits = (json.loads(p.read_text()) for p in files)
        absolute, change, receipt = assemble_budget(groups, curves, fits, budget)
        receipt["fits_sha256"] = {p.name: digest(p) for p in files}
        receipt["coverage_by_site_arm_state"] = []
        for key, sub in groups.groupby(["site", "arm", "state"], dropna=False):
            receipt["coverage_by_site_arm_state"].append(
                {
                    "site": key[0],
                    "arm": key[1],
                    "state": key[2],
                    "groups": len(sub),
                    "issued": np.isfinite(change[:, sub.index]).sum(1).tolist(),
                }
            )
        info["budgets"][str(budget)] = receipt
        names.extend(f"native_phenopop/{budget}_starts/{c}" for c in COMPONENTS)
        counts.extend(absolute)
        values.extend(change)
    package = folder / "forecasts.npz"
    payload = {
        "group_id": np.array(groups.group_id, str),
        "names": np.array(names),
        "values": np.stack(values),
        "counts": np.stack(counts),
    }
    if package.exists():
        with np.load(package) as z:
            if any(
                not (
                    np.array_equal(v, z[k], equal_nan=True)
                    if v.dtype.kind == "f"
                    else np.array_equal(v, z[k])
                )
                for k, v in payload.items()
            ):
                raise ValueError("Previously issued PhenoPop forecasts differ")
    else:
        np.savez_compressed(package, **payload)
    info["forecasts_sha256"] = digest(package)
    (folder / "coverage.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    assemble(args.folder, args.source)
