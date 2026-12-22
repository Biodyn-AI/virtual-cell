"""Forecast the next witnessed division in a daughter drawn from a completed-cycle cohort."""

import argparse
import json
from pathlib import Path

import numpy as np

from cycle_transfer import AGES, HORIZONS, duration_risk, library, phase_reference, preonset_risk
from cycle_transfer_damage import predict_time
from lineage_clock import load, save
from mammary_clock_external import sha

METHODS = ("mammary-time", "retinal-time", "cornwell-phase", "min-phase")


def export(results):
    frozen = load(results / "cycle_transfer_frozen.json.gz")
    fits = load(results / "cycle_transfer_damage_scores.json.gz")["fits"]
    lib = library(frozen["min_cells"])
    return dict(
        cornwell=frozen["cornwell"],
        min_durations=lib["phase"]["0.7"].tolist(),
        min_preonset={str(a): [preonset_risk(lib, a, h, "0.7") for h in HORIZONS] for a in AGES},
        time={g: {k: fit["all"][k] for k in ("cdk", "both")} for g, fit in fits.items()},
        inputs={
            p: sha(results / p)
            for p in ("cycle_transfer_frozen.json.gz", "cycle_transfer_damage_scores.json.gz")
        },
    )


def forecast(model, method, age, level, prior, onset_age, no_onset, early_foci=None, current_foci=None):
    if method not in METHODS or not np.isfinite(age) or not 6 <= age <= 30:
        raise ValueError("Use a supported donor clock and daughter age from 6 through 30 hours")
    if (onset_age is None) == (not no_onset) or (
        onset_age is not None and (not np.isfinite(onset_age) or not 2 <= onset_age <= age - 0.6 + 1e-8)
    ):
        raise ValueError(
            "Specify a confirmed onset with at least 0.6 h follow-up, or a witnessed no-onset history"
        )
    if (early_foci is None) != (current_foci is None):
        raise ValueError("Supply both original 53BP1 measurements or omit both")
    elapsed = None if no_onset else age - onset_age
    if method.endswith("-time"):
        if any(x is None or not np.isfinite(x) or x <= 0 for x in (level, prior)):
            raise ValueError("Time regression requires two positive finite DHB medians")
        mode = "both" if early_foci is not None else "cdk"
        if mode == "both" and not all(np.isfinite(x) and x >= 0 for x in (early_foci, current_foci)):
            raise ValueError("Foci counts must be finite and nonnegative")
        row = dict(age=age, level=level, prior=prior, elapsed=elapsed, early=early_foci, now=current_foci)
        p = predict_time([row], model["time"][method.split("-")[0]][mode])[0]
    else:
        if any(x is not None for x in (level, prior, early_foci, current_foci)):
            raise ValueError("A phase-clock forecast takes only age and confirmed onset status")
        if elapsed is None:
            p = [
                np.interp(age, AGES, [model["min_preonset"][str(a)][j] for a in AGES])
                for j in range(len(HORIZONS))
            ]
        elif method == "cornwell-phase":
            p = [phase_reference(np.array(model["cornwell"]), elapsed, h) for h in HORIZONS]
        else:
            p = [duration_risk(model["min_durations"], elapsed, h) for h in HORIZONS]
    return dict(
        method=method,
        elapsed_since_confirmed_DHB_rise=elapsed,
        age_hours=age,
        endpoint="witnessed division in selected complete cycles",
        probabilities={str(h): float(v) for h, v in zip(HORIZONS, p)},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    s = cli.add_subparsers(dest="operation", required=True)
    build = s.add_parser("export")
    build.add_argument("results", type=Path)
    build.add_argument("output", type=Path)
    predict = s.add_parser("predict")
    predict.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results/cycle_transfer_model.json.gz",
    )
    predict.add_argument("--method", choices=METHODS, required=True)
    predict.add_argument("--age", type=float, required=True)
    for n in ("cdk2", "prior-cdk2", "early-foci", "current-foci"):
        predict.add_argument("--" + n, type=float)
    status = predict.add_mutually_exclusive_group(required=True)
    status.add_argument("--onset-age", type=float, help="Physical age at first frame of sustained DHB >=0.7")
    status.add_argument(
        "--no-confirmed-onset",
        action="store_true",
        help="Full prefix available and no confirmed sustained crossing",
    )
    a = cli.parse_args()
    if a.operation == "export":
        save(a.output, export(a.results))
    else:
        try:
            state = forecast(
                load(a.model),
                a.method,
                a.age,
                a.cdk2,
                a.prior_cdk2,
                a.onset_age,
                a.no_confirmed_onset,
                a.early_foci,
                a.current_foci,
            )
        except ValueError as exc:
            cli.error(str(exc))
        print(json.dumps(state, indent=2))
