"""Transfer a variance-weighted decay estimate between successive chase intervals."""
import hashlib

import numpy as np


def assay_snapshot(observations):
    """Pool cultures by observed exposure and estimate the variance of log fraction."""
    counts = np.asarray(observations, dtype=float)
    if counts.ndim != 3 or counts.shape[2] != 2 or not np.isfinite(counts).all():
        raise ValueError("Expected finite gene-by-culture depth and event counts")
    depth, events = counts.transpose(2, 0, 1)
    if np.any((events < 0) | (events > depth)):
        raise ValueError("Converted bases must be between zero and covered bases")
    exposure = depth.sum(axis=1)
    measured = exposure > 0
    if not measured.any():
        raise ValueError("The assay has no measured genes")
    observed = np.divide(events.sum(axis=1), exposure, out=np.zeros_like(exposure), where=measured)
    observed[~measured] = np.median(observed[measured])
    smoothed = (events.sum(axis=1) + 0.5) / (exposure + 1)
    smoothed[~measured] = np.median(smoothed[measured])
    valid = depth > 0
    cultures = valid.sum(axis=1)
    log_culture = np.log((events + 0.5) / (depth + 1))
    center = (valid * log_culture).sum(axis=1) / np.maximum(cultures, 1)
    squared = (valid * (log_culture - center[:, None]) ** 2).sum(axis=1)
    empirical = squared / np.maximum(cultures * (cultures - 1), 1)
    counting = (1 - smoothed) / (smoothed * (exposure + 1))
    # Replicate disagreement already includes sampling noise. Counting noise is
    # the floor, avoiding counting the same component of variance twice.
    variance = np.maximum(empirical, counting)
    return dict(fraction=observed, smoothed=smoothed, variance=variance, depth=exposure,
                measured=measured, cultures=cultures)


def doubling_features(initial, recent, external_rate, interval_hours):
    first, last = assay_snapshot(initial), assay_snapshot(recent)
    rate = np.asarray(external_rate, dtype=float)
    if first["depth"].shape != last["depth"].shape or rate.shape != last["depth"].shape:
        raise ValueError("Assay gene rosters differ")
    if np.any(~np.isfinite(rate) | (rate < 0)) or not interval_hours > 0:
        raise ValueError("Invalid independent decay rate or time interval")
    both = first["measured"] & last["measured"]
    if not both.any():
        raise ValueError("The two input clocks have no jointly measured genes")
    change = np.log(last["smoothed"] / first["smoothed"])
    common = np.median(change[both])
    noise = first["variance"] + last["variance"]
    mad = np.median(np.abs(change[both] - common))
    signal = max(0.0, (1.4826 * mad) ** 2 - np.median(noise[both]))
    trust = np.divide(signal, signal + noise, out=np.zeros_like(noise), where=(signal+noise) > 0)
    trust[~both] = 0
    start = last["fraction"]
    physical = {
        "persistence": start,
        "site_median": np.full(len(start), np.median(start[last["measured"]])),
        "common_rate": np.clip(start * np.exp(common), 0, 1),
        "raw_exponential": np.clip(start * np.exp(np.where(both, change, common)), 0, 1),
        "external_rate": start * np.exp(-interval_hours * rate),
        "variance_shrinkage": np.clip(start * np.exp(common + trust * (change-common)), 0, 1),
    }
    features = dict(initial=first["fraction"], recent=start, initial_variance=first["variance"],
                    recent_variance=last["variance"], initial_log_depth=np.log1p(first["depth"]),
                    recent_log_depth=np.log1p(last["depth"]), initial_cultures=first["cultures"],
                    recent_cultures=last["cultures"], log_change=change, weight=trust,
                    interval_hours=np.full(len(start), interval_hours), external_log_change=-interval_hours*rate)
    features.update(physical)
    return features, physical


def excluded_context(genes, sites, folds, valid, fold, scope, budget=1024):
    """Select other chromosomes in a label-independent and reproducible order."""
    include = (folds != fold) & valid
    if scope != "pooled":
        include &= sites == scope
    def priority(i):
        key = f"HEK-doubling/105/{sites[i]}/{genes[i]}".encode()
        return hashlib.sha256(key).digest()
    return np.array(sorted(np.flatnonzero(include), key=priority)[:budget], dtype=int)
