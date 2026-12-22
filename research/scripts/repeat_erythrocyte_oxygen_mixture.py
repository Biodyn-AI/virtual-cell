"""Predict reported blood oxygen saturation with a mixture of paired-specimen models."""

from dataclasses import dataclass

import numpy as np
from repeat_erythrocyte_oxygen_binding import CURVES, binding
from scipy.optimize import minimize
from scipy.special import ndtr, softmax


def observation_mass(reading, center):
    """Probability of the reported, rounded and censored saturation interval."""
    low = np.where(reading <= 0.25, -np.inf, reading - 0.25) - center
    high = np.where(reading >= 99.75, np.inf, reading + 0.25) - center
    # Reflect positive tails before subtraction to retain narrow intervals near 100.
    lower, upper = np.where(low > 0, -high, low), np.where(low > 0, -low, high)
    return 0.9 * (ndtr(upper) - ndtr(lower)) + 0.1 * (ndtr(upper / 8) - ndtr(lower / 8))


def clipped_expectation(center):
    value = np.zeros_like(center, dtype=float)
    for noise, fraction in ((1.0, 0.9), (8.0, 0.1)):
        lo, hi = -center / noise, (100 - center) / noise
        inside = center * (ndtr(hi) - ndtr(lo))
        inside += (
            noise * (np.exp(-(lo**2) / 2) - np.exp(-(hi**2) / 2)) / np.sqrt(2 * np.pi)
        )
        value += fraction * (inside + 100 * ndtr(-hi))
    return value


@dataclass
class LatentField:
    center: np.ndarray
    reference_mass: np.ndarray
    evidence: np.ndarray


def latent_field(current, reference, reading):
    z = np.linspace(-4, 4, 31)
    prior = softmax(-0.5 * z**2)
    centers, reference_mass = [], []
    for curve in CURVES:
        for process in ("fixed", "affinity", "offset"):
            shift = 0.15 * z if process == "affinity" else np.zeros_like(z)
            offset = 2.0 * z if process == "offset" else 0
            centers.append(binding(current[:, None, :], curve, shift) + offset)
            mean = binding(reference[:, None, :], curve, shift) + offset
            reference_mass.append(observation_mass(reading[:, None], mean) * prior)
    mass = np.stack(reference_mass, axis=1)
    return LatentField(np.stack(centers, axis=1), mass, mass.sum(axis=2))


def conditional_fit(evidence, joint, patient_weights):
    """Estimate component weights on training outcomes only, conditional on the reference."""
    count = evidence.shape[1]

    def objective(logits):
        prior = softmax(logits)
        # For a mixture weight logit, the log marginal derivative is posterior minus prior.
        ref = evidence * prior
        both = joint * prior
        log_ref = np.log(ref.sum(axis=1))
        log_both = np.log(both.sum(axis=1))
        loss = patient_weights @ (log_ref - log_both) - np.log(prior).sum()
        gradient = patient_weights @ (
            ref / ref.sum(1, keepdims=True) - both / both.sum(1, keepdims=True)
        )
        return loss, gradient + count * prior - 1

    opt = minimize(
        objective, np.zeros(count), jac=True, method="L-BFGS-B", options={"ftol": 1e-12}
    )
    if not opt.success:
        raise ValueError(f"Conditional mixture optimizer failed: {opt.message}")
    return softmax(opt.x), {
        "success": bool(opt.success),
        "iterations": int(opt.nit),
        "loss": float(opt.fun),
    }


def mixture_forecast(field, prior, arm="primary"):
    """Predict from the unseen specimen's gases and its original reference observation."""
    evidence = field.evidence.copy()
    prior = np.asarray(prior).copy()
    if arm == "equal_prior":
        prior[:] = 1 / len(prior)
    if arm in ("drop_affinity", "drop_offset"):
        prior[(1 if arm == "drop_affinity" else 2) :: 3] = 0
    if arm in ("no_curve_evidence", "no_process_evidence"):
        grouped = evidence.reshape(len(evidence), len(CURVES), 3)
        axis = 1 if arm == "no_curve_evidence" else 2
        evidence = np.broadcast_to(
            grouped.mean(axis=axis, keepdims=True), grouped.shape
        ).reshape(evidence.shape)
    component = evidence * prior
    component /= component.sum(1, keepdims=True)
    probability = (
        field.reference_mass / field.evidence[:, :, None] * component[:, :, None]
    )
    centers = field.center
    if arm == "mean":
        return np.sum(probability * clipped_expectation(centers), axis=(1, 2))
    lower, upper = np.zeros(len(centers)), np.full(len(centers), 100.0)
    # Censoring maps the unconstrained median outside the reportable interval to its endpoint.
    for _ in range(25):
        mid = (lower + upper) / 2
        distance = mid[:, None, None] - centers
        cdf = 0.9 * ndtr(distance) + 0.1 * ndtr(distance / 8)
        below = np.sum(probability * cdf, axis=(1, 2)) < 0.5
        lower, upper = np.where(below, mid, lower), np.where(below, upper, mid)
    return (lower + upper) / 2
