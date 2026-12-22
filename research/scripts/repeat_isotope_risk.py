"""Predict complete treated isotope fractions from a control, treated M+0 and disjoint anchors."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from repeat_channels import transport, unit


def _reference(row):
    spectrum = np.asarray(row["reference"], dtype=float)
    if spectrum.ndim != 1 or len(spectrum) < 3 or not np.isfinite(spectrum).all():
        raise ValueError(
            "Provide a reference with M+0 and at least two finite heavy fractions"
        )
    if (
        np.any(spectrum < 0)
        or abs(spectrum.sum() - 1) > 0.02
        or not 0 <= row["zero"] <= 1
    ):
        raise ValueError(
            "Expected reference fractions and a target M+0 between zero and one"
        )
    return spectrum


def _loss(parameter, control, measured, weights, penalty):
    # The shifts only determine relative isotope abundance. Centering fixes their common offset.
    shift = parameter - parameter.mean()
    scaled = control * np.exp(shift)
    forecast = scaled / scaled.sum(axis=1, keepdims=True)
    difference = forecast - measured
    distance = np.sqrt(difference**2 + 0.0005**2)
    loss = 0.5 * weights @ distance.sum(axis=1) + penalty * np.mean(shift**2)
    derivative = 0.5 * weights[:, None] * difference / distance
    gradient = (
        (derivative - (derivative * forecast).sum(axis=1, keepdims=True)) * forecast
    ).sum(axis=0)
    gradient += 2 * penalty * shift / len(shift)
    return float(loss), gradient - gradient.mean()


def predict(target, anchors, penalty=0.001):
    """Use a common fitted multiplicative response on the labeled mass channels of one molecule."""
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Provide a finite positive regularization penalty")
    if len(anchors) < 3:
        raise ValueError(
            "Provide at least three disjoint, fully measured anchor compounds"
        )
    target_reference = _reference(target)
    target_heavy = unit(np.maximum(unit(target_reference[1:]), 0.0001))
    n = len(target_heavy)
    controls, observations, zero_changes, heavy_mass = [], [], [], []
    for anchor in anchors:
        reference = _reference(anchor)
        observed = np.asarray(anchor["observed"], dtype=float)
        if (
            observed.shape != reference.shape
            or not np.isfinite(observed).all()
            or np.any(observed < 0)
        ):
            raise ValueError("Provide complete, finite, nonnegative anchor fractions")
        if abs(observed.sum() - 1) > 0.02 or abs(observed[0] - anchor["zero"]) > 1e-8:
            raise ValueError(
                "Anchor M+0 and total abundance must agree with the reported fractions"
            )
        controls.append(transport(unit(reference[1:]), n))
        observations.append(transport(unit(observed[1:]), n))
        zero_changes.append(anchor["zero"] - reference[0])
        heavy_mass.append(1 - anchor["zero"])
    zero = target["zero"]
    if zero == 1:
        return np.r_[1.0, np.zeros(n)]
    controls = np.stack(controls)
    distance = np.abs(controls - target_heavy).sum(axis=1) / 2
    distance += 0.5 * np.abs(np.asarray(zero_changes) - (zero - target_reference[0]))
    weights = unit(np.exp(-4 * distance)) * np.asarray(heavy_mass)
    controls = np.maximum(controls, 0.0001)
    controls /= controls.sum(axis=1, keepdims=True)
    fit = minimize(
        _loss,
        np.zeros(n),
        args=(controls, np.stack(observations), weights, penalty),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-8.0, 8.0)] * n,
        options={"maxiter": 600, "ftol": 1e-12, "gtol": 1e-8, "maxls": 60},
    )
    if not fit.success:
        raise RuntimeError(f"Isotope response fit did not converge: {fit.message}")
    return np.r_[zero, (1 - zero) * unit(target_heavy * np.exp(fit.x - fit.x.mean()))]


def predict_file(source, destination, penalty=0.001):
    """Accept the project's masked input panels without requiring a held measurement file."""
    forecasts = {}
    for lab, entry in json.loads(source.read_text()).items():
        panel = entry["panel"]
        anchors = [
            panel[name] for name in sorted(panel) if panel[name]["role"] == "anchor"
        ]
        forecasts[lab] = {
            name: predict(row, anchors, penalty).tolist()
            for name, row in panel.items()
            if row["role"] == "held"
        }
    destination.write_text(json.dumps(forecasts, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="Masked inputs.json containing control spectra, target M+0 and measured anchors",
    )
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--penalty",
        type=float,
        default=0.001,
        help="Penalty on squared log responses; the external sparse-panel model uses 0.01",
    )
    args = parser.parse_args()
    predict_file(args.source, args.destination, args.penalty)
