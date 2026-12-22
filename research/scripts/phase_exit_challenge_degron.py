"""Forecast phase-specific mitosis after directly destabilizing endogenous cyclin A2."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit
from openpyxl import load_workbook

from phase_exit_challenge import (
    digest,
    grid,
    load,
    safe_logit,
    save,
    weighted_q,
    workbook,
)

SOURCE_HASH = "28d52a3bc1d2f7a27280a89e5406267e7e1f24eeaed234226f596ad848211e06"


def original(raw):
    p = raw / "41586_2023_6274_MOESM23_ESM.xlsx"
    if digest(p) != SOURCE_HASH:
        raise ValueError("RPE1 source changed")
    return load_workbook(p, read_only=True, data_only=True)


def survive(remaining, exit_times, p, speed):
    scaled = exit_times * speed
    return 1 - np.r_[0, np.cumsum(p)][np.searchsorted(scaled, remaining, side="right")]


def freeze(raw):
    measured = workbook(raw, 12)
    mitosis = workbook(raw, 11)
    rpe = original(raw)
    try:
        # Read the reference exit measurements, and only the *half-life* from
        # the activated-degron row. Its exit outcomes are prohibited in fitting.
        ref = next(
            measured["Fig. 3l"].iter_rows(min_row=9, max_row=9, values_only=True)
        )
        held = next(
            measured["Fig. 3l"].iter_rows(
                min_row=10, max_row=10, min_col=3, max_col=4, values_only=True
            )
        )
        if ref[2] != "RPE1 A2dd - DIA" or held[0] != "RPE1 A2dd + DIA":
            raise ValueError("Wrong RPE1 genotype")
        ratio = float(held[1] / ref[3])
        median = float(np.mean([v for v in ref[5:] if isinstance(v, (int, float))]))
        donor = list(mitosis["Fig. 2e"].values)
        t, p = grid(
            *zip(
                *[
                    (t, f)
                    for t, f in zip(donor[6][4:], donor[8][4:])
                    if isinstance(t, (int, float))
                ]
            )
        )
        t = t * median / weighted_q(t, p, 0.5)
        age, duration = np.array(
            [
                (a, d)
                for a, d in rpe["ED Fig. 10e"].iter_rows(
                    min_row=7, min_col=3, max_col=4, values_only=True
                )
                if isinstance(a, (int, float)) and isinstance(d, (int, float))
            ]
        ).T
        if len(age) != 280 or (duration < 0).any():
            raise ValueError("Unexpected untreated control trajectories")
        methods = {}
        support = {}
        for row in rpe["ED Fig. 10d"].iter_rows(
            min_row=7, min_col=3, max_col=9, values_only=True
        ):
            clock, veh, _, _, _, _, no_degron = row
            preds = {
                "vehicle_phase": veh,
                "inhibitor_phase": no_degron,
                "inhibitor_phase_power": float(no_degron ** (1 / ratio)),
            }
            for bw in (1, 2):
                weights = np.exp(-0.5 * ((age - clock) / bw) ** 2)
                weights /= sum(weights)
                if bw == 1:
                    support[int(clock)] = float(1 / (weights @ weights))
                for name in ("race", "fixed", "exponential"):
                    estimates = []
                    for scale in (1.0, ratio):
                        if name == "race":
                            v = survive(duration, t, p, scale)
                        elif name == "fixed":
                            v = (duration < median * scale).astype(float)
                        else:
                            v = np.exp(-np.log(2) * duration / (median * scale))
                        estimates.append(float(np.clip(veh * (weights @ v), 0, 1)))
                    pre, post = estimates
                    label = f"{name}_width{bw}"
                    preds[label] = post
                    preds[label + "_unchanged"] = pre
                    preds[label + "_control_anchored"] = float(
                        expit(
                            safe_logit(no_degron) + safe_logit(post) - safe_logit(pre)
                        )
                    )
            methods[str(clock)] = preds
        return {
            "forecasts": methods,
            "half_life_ratio": ratio,
            "baseline_exit_median": median,
            "vehicle_durations": len(age),
            "phase_effective_donor_n": support,
            "source_sha256": SOURCE_HASH,
        }
    finally:
        measured.close()
        mitosis.close()
        rpe.close()


def score(raw, frozen):
    rpe = original(raw)
    try:
        actual = {}
        for r in rpe["ED Fig. 10d"].iter_rows(
            min_row=7, min_col=3, max_col=17, values_only=True
        ):
            clock = r[0]
            m, g2, g0, total = r[11:]
            if not np.isclose(m + g2 + g0, 1, atol=0.001) or not np.isclose(
                total, 1, atol=0.001
            ):
                raise ValueError("Missing phase-specific fate")
            actual[str(clock)] = float(m)
        methods = {}
        for k in frozen["forecasts"]["1"]:
            y = np.array(list(actual.values()))
            p = np.array([frozen["forecasts"][a][k] for a in actual])
            methods[k] = {
                "mae_pp": float(np.mean(abs(y - p)) * 100),
                "expected_brier": float(np.mean(y * (1 - p) ** 2 + (1 - y) * p**2)),
            }
        methods["all_exit"] = {
            "mae_pp": float(100 * np.mean(list(actual.values()))),
            "expected_brier": float(np.mean(list(actual.values()))),
        }
        return {"observed_mitosis": actual, "scores": methods}
    finally:
        rpe.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    s = parser.add_subparsers(dest="mode", required=True)
    for op in ("freeze", "score"):
        q = s.add_parser(op)
        q.add_argument("raw", type=Path)
        if op == "score":
            q.add_argument("frozen", type=Path)
            q.add_argument("--sha256", required=True)
        q.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.mode == "freeze":
        out = freeze(args.raw)
    else:
        if digest(args.frozen) != args.sha256:
            raise ValueError("Changed preregistered degron forecasts")
        out = score(args.raw, load(args.frozen))
        out["forecast_sha256"] = args.sha256
    save(args.out, out)
