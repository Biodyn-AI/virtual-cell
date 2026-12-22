"""Published oxygen dissociation curves and single-reference affinity calibration."""

import numpy as np
from scipy.special import expit, logit, ndtr

CURVES = ("hill", "severinghaus", "kelman", "siggaard", "siggaard_estimated_be", "dash")


def binding(gases, curve, shift=0.0):
    """Functional saturation (%) at 37 Celsius. Positive log P50 shift lowers affinity."""
    oxygen, carbon, ph = np.moveaxis(np.asarray(gases), -1, 0)
    if curve == "dash":
        # At standard DPG and temperature the exact published O2 binding polynomial
        # cancels to these terms. The variable Hill slope uses actual O2 pressure.
        delta = ph + np.log10(0.69) - 7.24
        p50_ph = 26.8 + 1.2 * (-21.279 * delta + 8.872 * delta**2 - 1.47 * delta**3)
        p50_co2 = 26.8 + 1.7 * (0.0428 * (carbon - 40) + 3.64e-5 * (carbon - 40) ** 2)
        p50 = p50_ph * p50_co2 / 26.8
        hill = 2.8 - 1.2 * 10 ** (-oxygen / 29.2)
        return 100 * expit(hill * (np.log(oxygen / p50) - shift))
    if curve.startswith("siggaard"):
        # Siggaard-Andersen et al., 1984 tanh equation. Unmeasured DPG is standard.
        a = 1.04 * (7.4 - ph)
        if curve == "siggaard_estimated_be":
            bicarbonate = 0.0307 * carbon * 10 ** (ph - 6.105)
            a = a + 0.005 * 0.9287 * (bicarbonate - 24.4 + 14.83 * (ph - 7.4))
        x = np.log(oxygen * 0.133322368) - 1.946 - a - shift
        return 100 * expit(1.875 + x + (3.5 + a) * np.tanh(0.5343 * x))
    if curve == "severinghaus":
        # The published pressure-dependent Bohr coefficient is in natural logs.
        corrected = oxygen * np.exp(
            (np.power(oxygen / 26.6, 0.184) - 2.2) * (7.4 - ph) - shift
        )
        polynomial = corrected**3 + 150 * corrected
        return 100 * polynomial / (polynomial + 23400)
    corrected = (
        oxygen
        * 10 ** (0.40 * (ph - 7.4) + 0.06 * np.log10(40 / carbon))
        * np.exp(-shift)
    )
    if curve == "hill":
        return 100 * expit(2.7 * np.log(corrected / 26.8))
    if curve == "kelman":
        p = corrected
        top = p * (-8532.2289 + p * (2121.401 + p * (-67.073989 + p)))
        bottom = 935960.87 + p * (-31346.258 + p * (2396.1674 + p * (-67.104406 + p)))
        return 100 * np.clip(top / bottom, 0, 1)
    raise ValueError(f"Unknown dissociation curve {curve}")


def solve_shift(reference, measured, curve):
    lower = np.full(len(reference), -1.6)
    upper = np.full(len(reference), 1.6)
    for _ in range(32):
        midpoint = (lower + upper) / 2
        high_saturation = binding(reference, curve, midpoint) > measured
        lower = np.where(high_saturation, midpoint, lower)
        upper = np.where(high_saturation, upper, midpoint)
    return (lower + upper) / 2


def individualized(current, reference, measured, curve, weight):
    shift = solve_shift(reference, measured, curve)
    return binding(current, curve, weight * shift)


def posterior(current, reference, measured, curve, prior, noise, robust):
    """Marginalize latent log-affinity over reference rounding and specimen noise."""
    shifts = np.linspace(-0.65, 0.65, 81)
    prior_mass = np.exp(-0.5 * (shifts / prior) ** 2)
    ref = binding(reference[:, None, :], curve, shifts[None, :])
    # Saturation at 100% is right-censored by the reported percentage range.
    upper = np.where(measured >= 99.75, np.inf, measured + 0.25)
    lower = np.where(measured <= 0.25, -np.inf, measured - 0.25)
    likelihood = ndtr((upper[:, None] - ref) / noise) - ndtr(
        (lower[:, None] - ref) / noise
    )
    if robust:
        broad = ndtr((upper[:, None] - ref) / 8) - ndtr((lower[:, None] - ref) / 8)
        likelihood = 0.9 * likelihood + 0.1 * broad
    weights = (likelihood + 1e-14) * prior_mass
    weights /= weights.sum(axis=1, keepdims=True)
    return (weights * binding(current[:, None, :], curve, shifts[None, :])).sum(1)


def field(current, reference=None, measured=None):
    predictions = {}
    for curve in CURVES:
        pop = binding(current, curve)
        predictions[f"published/{curve}"] = pop
        if reference is None:
            continue
        baseline = binding(reference, curve)
        shift = solve_shift(reference, measured, curve)
        odds = logit(np.clip(measured / 100, 0.001, 0.999)) - logit(
            np.clip(baseline / 100, 0.001, 0.999)
        )
        for w in (0.25, 0.5, 0.75, 1.0):
            predictions[f"affinity/{curve}/{w}"] = binding(current, curve, w * shift)
            predictions[f"offset/{curve}/{w}"] = np.clip(
                pop + w * (measured - baseline), 0, 100
            )
            predictions[f"log_odds/{curve}/{w}"] = 100 * expit(
                logit(np.clip(pop / 100, 1e-9, 1 - 1e-9)) + w * odds
            )
        if curve in ("severinghaus", "dash", "siggaard"):
            for prior in (0.07, 0.15, 0.28):
                for noise in (1.0, 2.0, 4.0):
                    for robust in (False, True):
                        name = f"binding_posterior/{curve}/sd{prior}/noise{noise}/robust{int(robust)}"
                        predictions[name] = posterior(
                            current, reference, measured, curve, prior, noise, robust
                        )
    if reference is not None:
        predictions["reference_persistence"] = measured.copy()
    predictions["fixed_97"] = np.full(len(current), 97.0)
    return predictions
