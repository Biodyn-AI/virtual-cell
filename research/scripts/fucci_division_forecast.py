"""Forecast remaining time to mitosis from past FUCCI measurements in cycling RPE1 cells."""
import argparse
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

AGES = (8, 12, 16)
FRAMES_PER_HOUR = 12


def at_risk(frames, age):
    # Frame zero and the last frame mark successive mitoses in these selected tracks.
    return frames - 1 > FRAMES_PER_HOUR * age


def past_features(channels, age):
    stop = FRAMES_PER_HOUR * age + 1
    if channels.shape[0] != 2 or channels.shape[1] < stop:
        raise ValueError("Expected both reporter traces through the landmark")
    history = channels[:, :stop]
    if not np.isfinite(history).all():
        raise ValueError("Invalid fluorescence measurement in observed prefix")
    # Rank within each cell's observed past. This avoids dependence on the future
    # maximum in any strictly monotone normalization applied to the public tracks.
    ranks = (rankdata(history, axis=1) - .5) / stop
    current = np.median(ranks[:, -6:], axis=1)
    hourly = np.median(ranks[:, 1:].reshape(2, age, FRAMES_PER_HOUR), axis=2)
    # G1-to-S progression shows up as reporter accumulation and subsequent decline.
    # Six-frame medians suppress single-frame peaks. Skip the inherited birth signal.
    half_hours = np.median(ranks[:, 1:].reshape(2, 2 * age, 6), axis=2)[:, 2:]
    peak_lags = (half_hours.shape[1] - 1 - half_hours.argmax(axis=1)) / 2
    trough_lags = (half_hours.shape[1] - 1 - half_hours.argmin(axis=1)) / 2
    return np.r_[current, peak_lags, trough_lags, hourly.ravel()]


def live_features(measurements, age):
    # A live cell needs no known future division. Accept a trace that ends at
    # the decision frame, unlike completed donor cycles in the risk-set reader.
    if measurements.ndim == 3 and measurements.shape[-1] == 1:
        measurements = measurements[:, :, 0]
    if measurements.ndim != 2 or age not in AGES:
        raise ValueError("Expected a two-channel trace at an 8, 12, or 16 hour decision")
    return past_features(measurements, age)


def rows(archive_path, age, with_times):
    names, features, times = [], [], []
    with zipfile.ZipFile(archive_path) as archive:
        for name in sorted(archive.namelist()):
            channels = np.load(io.BytesIO(archive.read(name)), allow_pickle=False)
            if channels.ndim != 3 or channels.shape[::2] != (2, 1):
                raise ValueError(f"Unknown shape for {name}")
            if not at_risk(channels.shape[1], age):
                continue
            names.append(name)
            features.append(past_features(channels[:, :, 0], age))
            if with_times:
                times.append((channels.shape[1] - 1) / FRAMES_PER_HOUR - age)
    return names, np.asarray(features), np.asarray(times)


def neighbor_predictions(train, target, times, count=49):
    scale = train.std(axis=0)
    scale[scale < 1.e-7] = 1.
    _, indices = cKDTree(train / scale).query(target / scale, k=min(count, len(times)))
    nearby = times[np.asarray(indices).reshape(len(target), -1)]
    return np.column_stack([np.median(nearby, axis=1), (nearby <= 6).mean(axis=1)])


def predict(train, target, times):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler
    binary = times <= 6
    methods = {"age": np.tile([np.median(times), binary.mean()], (len(target), 1))}
    for name, columns in (("current", 2), ("turning_points", 6), ("history", train.shape[1])):
        methods[name] = neighbor_predictions(train[:, :columns], target[:, :columns], times)
    scale = StandardScaler().fit(train)
    donor, receiving = scale.transform(train), scale.transform(target)
    for name, regression, classification in (
        ("linear", Ridge(alpha=20.), LogisticRegression(max_iter=500)),
        ("boost", HistGradientBoostingRegressor(loss="absolute_error", max_iter=100,
                                               max_leaf_nodes=15, early_stopping=False, random_state=87),
         HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, l2_regularization=2.,
                                        early_stopping=False, random_state=87))):
        median = np.maximum(0., regression.fit(donor, times).predict(receiving))
        probability = classification.fit(donor, binary).predict_proba(receiving)[:, 1]
        methods[name] = np.column_stack([median, probability])
    methods["hybrid"] = .5 * (methods["turning_points"] + methods["boost"])
    return {k: v.tolist() for k, v in methods.items()}


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(donor_file, receivers):
    forecasts = {str(archive.name): {} for archive in receivers}
    for age in AGES:
        _, donor, times = rows(donor_file, age, True)
        targets = [rows(path, age, False)[:2] for path in receivers]
        combined = predict(donor, np.vstack([values for _, values in targets]), times)
        start = 0
        for archive, (names, _) in zip(receivers, targets):
            end = start + len(names)
            forecasts[archive.name][age] = {"ids": names, "training_n": len(donor),
                "methods": {method: values[start:end] for method, values in combined.items()}}
            start = end
    return {"inputs": {p.name: fingerprint(p) for p in (donor_file, *receivers)}, "forecasts": forecasts}


def score(archive, payload, digest):
    from sklearn.metrics import roc_auc_score
    if fingerprint(payload) != digest:
        raise ValueError("Forecast seal differs")
    saved = json.loads(gzip.decompress(payload.read_bytes()))
    if fingerprint(archive) != saved["inputs"][archive.name]:
        raise ValueError("Receiving measurement archive differs")
    scores = {}
    for age in AGES:
        held = saved["forecasts"][archive.name][str(age)]
        names, _, times = rows(archive, age, True)
        if names != held["ids"]:
            raise ValueError("Receiving cells differ")
        binary = times <= 6
        comparisons = {}
        errs = {}
        for method, values in held["methods"].items():
            hours, risk = np.asarray(values).T
            loss = np.array([np.abs(hours - times), (risk - binary) ** 2])
            errs[method] = loss
            comparisons[method] = dict(zip(("mae_h","brier"), loss.mean(axis=1).tolist()))
            comparisons[method]["auc"] = float(roc_auc_score(binary, risk)) if np.unique(binary).size > 1 else None
        rng = np.random.default_rng(656)
        indices = rng.integers(0, len(times), (1000, len(times)))
        contrasts = {}
        for other, loss in errs.items():
            if other == "hybrid":
                continue
            differences = (errs["hybrid"] - loss)[:, indices].mean(axis=2)
            contrasts[other] = np.quantile(differences, [.025,.975], axis=1).T.tolist()
        scores[age] = {"at_risk": len(times), "events": int(binary.sum()), "methods": comparisons,
                       "hybrid_minus_method_intervals_mae_brier": contrasts}
    return {"forecast_sha256": digest, "scores": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("freeze")
    fit.add_argument("donor", type=Path)
    fit.add_argument("receivers", nargs="+", type=Path)
    evaluate = sub.add_parser("score")
    evaluate.add_argument("receiver", type=Path)
    evaluate.add_argument("frozen", type=Path)
    evaluate.add_argument("--expected", required=True)
    live = sub.add_parser("predict-track")
    live.add_argument("donor", type=Path)
    live.add_argument("track", type=Path, help="Two channels, five-minute frames since birth, in the published order")
    live.add_argument("--age", type=int, required=True, choices=AGES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "predict-track":
        current = live_features(np.load(args.track, allow_pickle=False), args.age)
        _, train, times = rows(args.donor, args.age, True)
        estimates = predict(train, current[None, :], times)
        print(json.dumps({k:{"remaining_hours":v[0][0], "probability_next_six_hours":v[0][1]}
                          for k, v in estimates.items()}, indent=2, allow_nan=False))
        return
    if args.output is None:
        parser.error("Supply --output for freeze and score")
    output = (freeze(args.donor, args.receivers) if args.action == "freeze"
              else score(args.receiver, args.frozen, args.expected))
    args.output.write_bytes(gzip.compress(json.dumps(output, sort_keys=True, allow_nan=False,
                                          separators=(",", ":")).encode(), mtime=0))
    print(fingerprint(args.output))


if __name__ == "__main__":
    main()
