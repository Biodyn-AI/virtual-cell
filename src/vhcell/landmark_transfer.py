"""Fit an assay-specific profile predictor using the same learning rule across tasks."""

from dataclasses import dataclass, fields
import hashlib
import warnings

import numpy as np


METHODS = ("median", "ridge_0.1", "ridge_1", "gaussian_ridge", "neighbors")


def _matrix(values, name):
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or not all(array.shape) or np.isinf(array).any():
        raise ValueError(f"{name} must be a nonempty matrix containing finite values or NaNs")
    return array


def group_folds(groups):
    """Keep repeated samples together. Hashing makes the assignment independent of row order."""
    groups = np.asarray(groups)
    if groups.ndim != 1 or any(g is None or str(g).strip().lower() in {"", "nan", "<na>"} for g in groups):
        raise ValueError("Provide one nonmissing historical group identity for each row")
    labels = sorted(set(groups.astype(str)), key=lambda g: hashlib.sha256(g.encode()).digest())
    if len(labels) < 2:
        raise ValueError("Fitting the blend requires at least two historical groups")
    fold = {g: i % min(4, len(labels)) for i, g in enumerate(labels)}
    return np.array([fold[str(g)] for g in groups])


def _median(values):
    # A missing historical column carries no signal in this fold.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nan_to_num(np.nanmedian(values, axis=0))


def _distances(query, reference):
    norm = np.sum(query**2, axis=1)[:, None] + np.sum(reference**2, axis=1)[None, :]
    return np.maximum(norm - 2 * (query @ reference.T), 0)


@dataclass
class LandmarkTransfer:
    pilot_center: np.ndarray
    pilot_scale: np.ndarray
    reference: np.ndarray
    median: np.ndarray
    mean: np.ndarray
    observed: np.ndarray
    linear_small: np.ndarray
    linear_large: np.ndarray
    gaussian_dual: np.ndarray
    bandwidth_squared: np.ndarray
    weights: np.ndarray

    def _base_predictions(self, query):
        standardized = np.where(np.isnan(query), 0, (query - self.pilot_center) / self.pilot_scale)
        squared = _distances(standardized, self.reference)
        kernel = np.exp(-squared / (2 * self.bandwidth_squared))
        count = min(len(self.reference), max(1, round(len(self.reference) ** 0.5)))
        # A stable ordering also makes zero-distance ties reproducible.
        neighbors = np.argsort(squared, axis=1, kind="stable")[:, :count]
        nearest = np.stack([self.observed[indices].mean(axis=0) for indices in neighbors])
        return (np.broadcast_to(self.median, nearest.shape),
                self.mean + standardized @ self.linear_small,
                self.mean + standardized @ self.linear_large,
                self.mean + kernel @ self.gaussian_dual, nearest)

    def predict(self, new_pilots):
        query = _matrix(new_pilots, "new_pilots")
        if query.shape[1] != self.reference.shape[1]:
            raise ValueError("The pilot columns must match the training panel in order and count")
        batches = []
        for start in range(0, len(query), 128):
            bases = self._base_predictions(query[start:start + 128])
            batches.append(sum(weight * base for weight, base in zip(self.weights, bases)))
        return np.concatenate(batches)

    def save(self, path):
        np.savez_compressed(path, **{field.name: getattr(self, field.name) for field in fields(self)})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            return cls(**{field.name: archive[field.name] for field in fields(cls)})


def _fit_bases(pilots, outcomes):
    center = _median(pilots)
    dev = np.where(np.isnan(pilots), 0, pilots - center)
    scale = np.sqrt((dev**2).sum(axis=0) / np.maximum(1, np.isfinite(pilots).sum(axis=0)))
    scale = np.where(scale > 1e-12, scale, 1)
    reference = dev / scale
    median = _median(outcomes)
    mean = np.nansum(outcomes, axis=0) / np.maximum(1, np.isfinite(outcomes).sum(axis=0))
    observed = np.where(np.isnan(outcomes), mean, outcomes)
    residual = observed - mean
    # The normalized linear kernel has average scale near one. Solve in primal
    # space when pilots are fewer than training rows; both give the same map.
    width = reference.shape[1]
    if width <= len(reference):
        gram = reference.T @ reference
        eigenvalues, vectors = np.linalg.eigh(gram)
        projected = (vectors.T @ reference.T) @ residual
        def linear(penalty):
            return vectors @ (projected / (np.maximum(eigenvalues, 0)[:, None] + width * penalty))
    else:
        gram = reference @ reference.T
        eigenvalues, vectors = np.linalg.eigh(gram)
        projected = vectors.T @ residual
        def linear(penalty):
            return (reference.T @ vectors) @ (projected / (np.maximum(eigenvalues, 0)[:, None] + width * penalty))
    squared = _distances(reference, reference)
    pairs = squared[np.triu_indices(len(reference), k=1)]
    bandwidth = np.median(pairs[pairs > 1e-12]) if np.any(pairs > 1e-12) else 1.0
    kernel = np.exp(-squared / (2 * bandwidth))
    kernel.flat[::len(kernel) + 1] += 0.1
    dual = np.linalg.solve(kernel, residual)
    initial = np.full((len(METHODS), outcomes.shape[1]), 1 / len(METHODS))
    return LandmarkTransfer(center, scale, reference, median, mean, observed, linear(0.1),
                            linear(1.0), dual, np.asarray(bandwidth), initial)


def _mix_weights(gram):
    """Minimize each positive semidefinite quadratic over the probability simplex."""
    count = gram.shape[1]
    weights = np.full((len(gram), count), 1 / count)
    step = 1 / np.maximum(np.linalg.eigvalsh(gram)[:, -1], 1e-12)
    # Accelerated projected gradient; the simplex projection uses sorted thresholds.
    previous = weights
    for i in range(160):
        point = weights + i / (i + 3) * (weights - previous)
        proposal = point - step[:, None] * np.einsum("tij,tj->ti", gram, point)
        ordered = np.sort(proposal, axis=1)[:, ::-1]
        thresholds = (ordered.cumsum(axis=1) - 1) / np.arange(1, count + 1)
        support = (ordered > thresholds).sum(axis=1) - 1
        previous, weights = weights, np.maximum(proposal - thresholds[np.arange(len(gram)), support, None], 0)
    return weights.T


def fit_landmark_transfer(pilots, outcomes, groups):
    """Fit on historical donors only; the outcome axis can represent genes, drugs or times."""
    pilots = _matrix(pilots, "pilots")
    outcomes = _matrix(outcomes, "outcomes")
    groups = np.asarray(groups)
    folds = group_folds(groups)
    if len(pilots) != len(outcomes) or len(pilots) != len(groups):
        raise ValueError("Pilot, outcome and group rows must be aligned")
    if not np.isfinite(outcomes).any(axis=0).all():
        raise ValueError("Every outcome needs at least one observed training value")
    _, indices, counts = np.unique(groups.astype(str), return_inverse=True, return_counts=True)
    row_mass = 1 / counts[indices]
    methods = len(METHODS)
    gram = np.zeros((outcomes.shape[1], methods, methods))
    mass = np.zeros(outcomes.shape[1])
    for fold in np.unique(folds):
        train = folds != fold
        model = _fit_bases(pilots[train], outcomes[train])
        historical = np.isfinite(outcomes[train]).any(axis=0)
        for test in np.array_split(np.flatnonzero(~train), max(1, (np.sum(~train) + 127) // 128)):
            observed = np.isfinite(outcomes[test]) & historical
            errors = [np.where(observed, y - outcomes[test], 0) * np.sqrt(row_mass[test, None])
                      for y in model._base_predictions(pilots[test])]
            mass += (observed * row_mass[test, None]).sum(axis=0)
            for i, first in enumerate(errors):
                for j in range(i + 1):
                    gram[:, i, j] += np.einsum("ij,ij->j", first, errors[j])
    row, col = np.tril_indices(methods, k=-1)
    gram[:, col, row] = gram[:, row, col]
    # Normalize each target by its out-of-fold median-baseline MSE so a physical
    # unit conversion cannot make one target dominate the shared prior.
    variance = gram[:, 0, 0] / np.maximum(1, mass)
    informative = variance > 0
    gram[informative] /= variance[informative, None, None]
    pooled = (gram[informative] / np.maximum(1, mass[informative, None, None])).mean(axis=0) if informative.any() else np.eye(methods)
    fitted = _fit_bases(pilots, outcomes)
    fitted.weights = _mix_weights(gram + 24 * pooled[None, :, :])
    return fitted
