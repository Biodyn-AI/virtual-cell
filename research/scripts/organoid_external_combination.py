"""Score frozen same-dose single-agent combination forecasts in the external Korean organoid assay."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def forecasts(monotherapy, source_log_ratio):
    first, second = monotherapy.T
    bliss = first * second
    return {
        "bliss": bliss,
        "hsa": np.minimum(first, second),
        "additive": np.maximum(0, first + second - 1),
        "fluorouracil": first,
        "oxaliplatin": second,
        "partial_source": bliss * np.exp(0.75 * source_log_ratio),
        "full_source": bliss * np.exp(source_log_ratio),
    }


def freeze(source_bank, single, folder):
    source_hash = "857f73b693695aed5451970a179446e3c5c88b3092948b16520ae1b3e7486576"
    if hashlib.sha256(source_bank.read_bytes()).hexdigest() != source_hash:
        raise ValueError("Historical Sanger source has changed")
    folder.mkdir(exist_ok=True, parents=True)
    with np.load(source_bank) as source:
        mono = source["source_single"]
        ratio = np.median(np.log(source["source_combo"] / (mono[:1] * mono[1:])))
    measurements = json.loads(single.read_text())
    matrix = np.array(measurements["monotherapy"], dtype=float)
    bank = forecasts(matrix, ratio)
    out = dict(
        donors=measurements["donors"],
        dose_uM=measurements["dose_uM"],
        source_sha256=source_hash,
        source_log_ratio=float(ratio),
        single_sha256=hashlib.sha256(single.read_bytes()).hexdigest(),
        forecasts={k: v.tolist() for k, v in bank.items()},
    )
    (folder / "forecasts.json").write_text(json.dumps(out, indent=2) + "\n")
    print(hashlib.sha256((folder / "forecasts.json").read_bytes()).hexdigest())


def error_interval(actual, prediction_low, prediction_high, digitization_error):
    """Range of absolute errors over intervals for the observed and predicted values."""
    observed_low = actual - digitization_error
    observed_high = actual + digitization_error
    low = np.maximum(
        0, np.maximum(prediction_low - observed_high, observed_low - prediction_high)
    )
    high = np.maximum(
        abs(prediction_low - observed_high), abs(prediction_high - observed_low)
    )
    return low, high


def score(truth, folder, seal_sha256):
    path = folder / "forecasts.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != seal_sha256:
        raise ValueError("Frozen vectors changed")
    sealed = json.loads(path.read_text())
    measurements = json.loads(truth.read_text())
    if (
        sealed["donors"] != measurements["donors"]
        or sealed["dose_uM"] != measurements["dose_uM"]
    ):
        raise ValueError("Donor/dose alignment differs")
    target = np.array(measurements["combination"])
    donors = np.array(sealed["donors"])
    dose = np.array(sealed["dose_uM"])
    patients = sorted(set(donors))
    available = sealed["forecasts"]
    errors = {n: abs(np.asarray(pred) - target) for n, pred in available.items()}
    pixel_error = 1 / np.asarray(measurements["pixels_per_unit"])
    individual = np.column_stack([available["fluorouracil"], available["oxaliplatin"]])
    # All registered response rules are monotone in each nonnegative monotherapy signal.
    lower = forecasts(
        np.maximum(0, individual - pixel_error[:, None]), sealed["source_log_ratio"]
    )
    upper = forecasts(individual + pixel_error[:, None], sealed["source_log_ratio"])
    primary = errors["partial_source"]
    baseline = errors["bliss"]
    rng = np.random.default_rng(20261205)
    delta = np.array([np.mean((baseline - primary)[donors == p]) for p in patients])
    boot = delta[rng.integers(len(patients), size=(10000, len(patients)))].mean(axis=1)
    methods = {}
    for name, pred in available.items():
        pred = np.asarray(pred)
        rank = []
        for patient in patients:
            index = np.flatnonzero(donors == patient)
            index = index[np.argsort(dose[index])]
            if len(index) != 2:
                raise ValueError("Expected two doses in a patient")
            observed = np.sign(np.diff(target[index])[0])
            forecast = np.sign(np.diff(pred[index])[0])
            if observed:
                rank.append(0.5 if forecast == 0 else float(forecast == observed))
        low, high = error_interval(target, lower[name], upper[name], pixel_error)
        methods[name] = {
            "one_pixel_mae_interval": [float(low.mean()), float(high.mean())],
            "fully_masked_low_dose_mae": float(errors[name][dose == 2].mean()),
            "mae": float(errors[name].mean()),
            "rmse": float(np.sqrt(np.mean((pred - target) ** 2))),
            "patient_mae": {
                p: float(errors[name][donors == p].mean()) for p in patients
            },
            "fraction_dose_ordered": float(np.mean(rank)),
        }
    out = {
        "n_patients": len(patients),
        "n": len(target),
        "methods": methods,
        "bliss_minus_primary_bootstrap_95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "bliss_minus_primary_patient_differences": dict(zip(patients, delta.tolist())),
    }
    (folder / "scores.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    create = sub.add_parser("freeze")
    create.add_argument("source_bank", type=Path)
    create.add_argument("single", type=Path)
    create.add_argument("folder", type=Path)
    compare = sub.add_parser("score")
    compare.add_argument("truth", type=Path)
    compare.add_argument("folder", type=Path)
    compare.add_argument("seal_sha256")
    args = parser.parse_args()
    if args.operation == "freeze":
        freeze(args.source_bank, args.single, args.folder)
    else:
        score(args.truth, args.folder, args.seal_sha256)
