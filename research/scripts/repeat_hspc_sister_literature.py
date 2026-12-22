"""Fit the published sister timing/fate law with two unidentified division-time classes.

The original paper used four phenotypes and additional terminal immunophenotyping.
This clock-only reduction uses the same labelled lifetimes available to the F42 field.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_hspc_sister_clock import HOURS
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri

NODES, WEIGHTS = np.polynomial.legendre.leggauss(20)
NODES, WEIGHTS = (NODES + 1) / 2, WEIGHTS / 2
STATES = ("HSC", "MPP", "HPC")


def class_weights(fast_probability, concordance):
    p = np.column_stack([fast_probability, 1 - np.asarray(fast_probability)])
    separate = p[:, :, None] * p[:, None, :]
    matched = p[:, :, None] * np.eye(2)[None, :, :]
    return concordance * matched + (1 - concordance) * separate


def normal_interval(lo, hi):
    # Subtract survivor functions in the right tail to preserve small probabilities.
    return np.where(lo > 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))


def rectangles(bounds, means, deviations, timing_rho):
    """Return one bivariate probability per row and ordered latent sister pair."""
    bounds = np.asarray(bounds, float)
    if np.any(bounds < 0) or np.any(bounds[:, ::2] > bounds[:, 1::2]):
        raise ValueError("Invalid observed division-time intervals")
    with np.errstate(divide="ignore"):
        logs = np.log(bounds)
    joint = np.empty((len(bounds), 2, 2))
    for i in range(2):
        xlo, xhi = ((logs[:, :2] - means[i]) / deviations[i]).T
        width = normal_interval(xlo, xhi)
        reflected = xlo > 0
        start = np.where(reflected, ndtr(-xhi), ndtr(xlo))
        # Integrate over truncated *probability*, including a right-censored first sister.
        quantiles = start[:, None] + width[:, None] * NODES
        z = ndtri(np.clip(quantiles, 1e-300, 1 - 1e-15))
        z = np.where(reflected[:, None], -z, z)
        scale = np.sqrt(1 - timing_rho**2)
        for j in range(2):
            ylo, yhi = ((logs[:, 2:] - means[j]) / deviations[j]).T
            conditional = normal_interval(
                (ylo[:, None] - timing_rho * z) / scale,
                (yhi[:, None] - timing_rho * z) / scale,
            )
            joint[:, i, j] = width * (conditional @ WEIGHTS)
    return joint


def conditional_survival(age, frame, joint, means, deviations, rho):
    """Condition jointly on observing one split in its frame and its sister at risk."""
    age, frame = np.asarray(age), np.asarray(frame)
    outcomes = []
    for horizon in np.r_[0, HOURS]:
        bounds = np.column_stack(
            [np.maximum(0, age - frame), age, age + horizon, np.full(len(age), np.inf)]
        )
        mass = rectangles(bounds, means, deviations, rho)
        outcomes.append(np.sum(joint * mass, axis=(1, 2)))
    likelihood = np.column_stack(outcomes)
    if np.any(likelihood[:, 0] <= 0):
        raise ValueError(
            "The fitted lifetime model gives no support to an issued split"
        )
    return likelihood[:, 1:] / likelihood[:, [0]]


def fit(pairs, fate, timing, calibration_frame):
    # Ties in the published observation interval carry information about synchrony.
    # A censored daughter contributes probability above her last recorded age.
    pair_bounds = []
    for suffix in ("1", "2"):
        age = pairs["t" + suffix].to_numpy()
        observed = pairs["e" + suffix].to_numpy(bool)
        pair_bounds.extend(
            [
                np.where(observed, np.maximum(0, age - calibration_frame), age),
                np.where(observed, age, np.inf),
            ]
        )
    states = np.array([STATES.index(k) for k in pairs.state])
    donors = pairs.groupby("group").id.transform("size").to_numpy()
    weights = (1 / donors) / (1 / donors).sum()
    mixture = np.bincount(states, weights=weights, minlength=len(STATES))
    # Collapse identical observed rectangles within their recorded founder state.
    support, inverse = np.unique(
        np.column_stack([states, *pair_bounds]), axis=0, return_inverse=True
    )
    weighted_support = np.bincount(inverse, weights=weights)
    state = support[:, 0].astype(int)
    bounds = support[:, 1:]
    domain = [(np.log(3), np.log(70))] * 2 + [(0.12, 1.4)] * 2 + [(0.015, 0.985)] * 3
    if fate:
        domain.append((0, 0.995))
    if timing:
        domain.append((0, 0.995))

    def unpack(par):
        return (
            par[:2],
            par[2:4],
            par[4:7],
            par[7] if fate else 0.0,
            par[-1] if timing else 0.0,
        )

    def objective(par):
        means, deviations, probabilities, h, c = unpack(par)
        joint = class_weights(probabilities[state], h)
        likelihood = np.sum(
            joint * rectangles(bounds, means, deviations, c), axis=(1, 2)
        )
        return float(-weighted_support @ np.log(np.maximum(likelihood, 1e-300)))

    attempts = []
    for fast, slow, correlation in ((11, 24, 0.78), (15, 30, 0.95)):
        initial = [np.log(fast), np.log(slow), 0.32, 0.46, 0.35, 0.55, 0.7]
        initial += ([0.65] if fate else []) + ([correlation] if timing else [])
        opt = minimize(
            objective,
            initial,
            bounds=domain,
            method="L-BFGS-B",
            options={"maxiter": 110, "ftol": 2e-8, "maxls": 25},
        )
        attempts.append(
            {
                "loss": float(opt.fun),
                "iterations": opt.nit,
                "success": bool(opt.success),
                "message": str(opt.message),
                "parameters": opt.x.tolist(),
            }
        )
    best = min(attempts, key=lambda a: a["loss"])
    means, dev, p, h, c = unpack(np.array(best["parameters"]))
    joint = class_weights(p, h)
    return {
        "calibration_frame_hours": calibration_frame,
        "means": means.tolist(),
        "deviations": dev.tolist(),
        "fate_rho": float(h),
        "timing_rho": float(c),
        "state_joint": joint.tolist(),
        "unknown_joint": np.average(joint, axis=0, weights=mixture).tolist(),
        "starts": attempts,
    }


def run(folder, dest, calibration_frame=2):
    dest.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(folder / "source/cord_pair_lifetimes.csv")
    query = pd.read_csv(folder / "source/early.csv")
    names, predictions = [], []
    for h, c in ((False, False), (True, False), (False, True), (True, True)):
        name = f"two_timing_classes_H{int(h)}C{int(c)}"
        path = dest / (name + ".json")
        # Each scenario refits all permitted parameters with identical donor weighting.
        parameters = fit(pairs, h, c, calibration_frame)
        path.write_text(json.dumps(parameters, indent=2, allow_nan=False) + "\n")
        state_joint = dict(zip(STATES, parameters["state_joint"]))
        joint = np.array(
            [
                state_joint.get(state, parameters["unknown_joint"])
                for state in query.state
            ]
        )
        forecast = conditional_survival(
            query.age,
            query.frame_h,
            joint,
            parameters["means"],
            parameters["deviations"],
            parameters["timing_rho"],
        )
        if not np.isfinite(forecast).all() or np.any(np.diff(forecast, axis=1) > 1e-10):
            raise ValueError("Invalid conditional survivor functions")
        names.append(name)
        predictions.append(forecast)
        print(name, parameters["timing_rho"], flush=True)
    np.savez_compressed(
        dest / "forecasts.npz",
        ids=query.id.to_numpy(str),
        names=names,
        survival=np.asarray(predictions),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--calibration-frame", type=int, choices=(1, 2), default=2)
    run(**vars(cli.parse_args()))
