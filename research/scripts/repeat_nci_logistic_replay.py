"""Reproduce the six-feature NCI net-loss classifier with Newton's method."""

import numpy as np
from scipy.special import expit


def physical_logistic(features, labels, queries):
    features = np.asarray(features, dtype=float)
    queries = np.asarray(queries, dtype=float)
    labels = np.asarray(labels, dtype=float)
    center = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale == 0] = 1
    design = np.column_stack((np.ones(len(features)), (features - center) / scale))
    query_design = np.column_stack((np.ones(len(queries)), (queries - center) / scale))
    # Sum the negative log likelihood. C=.25 penalizes the slopes with inverse C=4.
    penalty = np.full(design.shape[1], 4.0)
    penalty[0] = 0
    coefficients = np.zeros(design.shape[1])

    def objective(candidate):
        linear = design @ candidate
        return np.sum(np.logaddexp(0.0, linear) - labels * linear) + .5 * np.dot(penalty, candidate ** 2)

    for iteration in range(50):
        fitted = expit(design @ coefficients)
        gradient = design.T @ (fitted - labels) + penalty * coefficients
        max_gradient = float(np.max(np.abs(gradient)))
        if max_gradient < 1e-9:
            return {
                "probabilities": expit(query_design @ coefficients),
                "coefficients": coefficients,
                "center": center,
                "scale": scale,
                "max_gradient": max_gradient,
                "iterations": iteration,
            }
        curvature = fitted * (1 - fitted)
        hessian = design.T @ (curvature[:, None] * design) + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        value = objective(coefficients)
        fraction = 1.0
        # Backtrack only when the decrease exceeds objective roundoff.
        while objective(coefficients - fraction * step) > value + np.spacing(value) * 4:
            fraction *= .5
            if fraction < 1e-12:
                raise ArithmeticError("Newton step failed to decrease logistic loss")
        coefficients -= fraction * step
    raise ArithmeticError("Logistic gradient did not converge")
