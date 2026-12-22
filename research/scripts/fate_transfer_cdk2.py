"""Forecast low CDK2 reporter activity across two independently published MCF10A studies."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from lineage_clock import load, save

LO = "705524ea8f44f0580c88a919ac5a844fd4479a85001272e5cbb34601793ca691"
PAUL = "844f5225633b7c95065025aadc8019d5c3f68f7db18902e59562b976a88550d9"
ARMS = ("MM", "ZD")
HORIZONS = (6, 12)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def lo_array(sheet, frames):
    return np.array(list(sheet.iter_rows(min_row=5, max_row=325, min_col=2, max_col=frames + 1,
                                         values_only=True)), dtype=float)


def hourly(traces):
    a = np.asarray(traces, dtype=float)
    windows = a[:, :a.shape[1] // 5 * 5].reshape(len(a), -1, 5)
    count = np.isfinite(windows).sum(2)
    return np.divide(np.nansum(windows, axis=2), count, where=count >= 3,
                     out=np.full(count.shape, np.nan))


def read_lo(path, frames):
    from openpyxl import load_workbook

    if digest(path) != LO:
        raise ValueError("Unexpected Lo source file")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        return {arm: hourly(lo_array(book[arm], frames)) for arm in ARMS}
    finally:
        book.close()


def read_donor(path):
    from openpyxl import load_workbook
    from review_paul_cdk2_activity import BLOCKS, SHEET

    if digest(path) != PAUL:
        raise ValueError("Unexpected Paul source file")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = list(book[SHEET].values)
        panels = []
        for arm, (title, start) in BLOCKS.items():
            if rows[title-1][0] != arm:
                raise ValueError("Unexpected donor condition")
            panels.append(hourly([row[1:117] for row in rows[start-1:start+199]]))
        return np.vstack(panels)
    finally:
        book.close()


def labels(activity, dwell):
    states = np.digitize(activity, [.8, 1.2])
    states[~np.isfinite(activity)] = -1
    ages = np.zeros_like(states)
    for i in range(1, states.shape[1]):
        same = (states[:, i] >= 0) & (states[:, i] == states[:, i-1])
        ages[same, i] = np.minimum(ages[same, i-1] + 1, dwell - 1)
    return states, ages


def transition(states, ages, dwell, start=0, prior=None):
    now, after = states[:, start:-1], states[:, start+1:]
    keep = (now >= 0) & (after >= 0)
    rows = (now * dwell + ages[:, start:-1])[keep]
    counts = np.zeros((3 * dwell, 3))
    np.add.at(counts, (rows, after[keep]), 1.)
    if prior is None:
        counts += 1 / 3
    else:
        counts += 20 * prior.reshape(3*dwell, 3, dwell).sum(2)
    rates = counts / counts.sum(1, keepdims=True)
    # Enter a different state at duration zero. Staying increments duration.
    matrix = np.zeros((3*dwell, 3*dwell))
    for row in range(3*dwell):
        for target in range(3):
            age = min(row % dwell + 1, dwell-1) if row // dwell == target else 0
            matrix[row, target*dwell + age] = rates[row, target]
    return matrix


def features(activity, end, ages):
    recent = activity[:, end-2:end+1]
    return np.column_stack((recent[:, -1], recent[:, -1] - recent[:, -2],
                            recent[:, -1] - recent[:, 0], np.std(recent, axis=1), ages[:, end]))


def examples(activity, horizon):
    _, ages = labels(activity, 4)
    predictors, events = [], []
    for end in range(2, activity.shape[1] - horizon):
        x = features(activity, end, ages)
        y = activity[:, end+horizon]
        keep = np.isfinite(x).all(1) & np.isfinite(y)
        predictors.append(x[keep])
        events.append(y[keep] < .8)
    return np.vstack(predictors), np.concatenate(events).astype(float)


def direct(activity, horizon, query):
    x, y = examples(activity, horizon)
    mean, scale = x.mean(0), np.maximum(x.std(0), .02)
    xs, qs = (x - mean) / scale, (query - mean) / scale
    def loss(coef):
        logits = xs @ coef[:-1] + coef[-1]
        residual = expit(logits) - y
        return (np.logaddexp(0, logits).sum() - y@logits + 2*(coef[:-1]@coef[:-1]),
                np.r_[xs.T@residual + 4*coef[:-1], residual.sum()])
    fitted = minimize(loss, np.zeros(x.shape[1]+1), method="L-BFGS-B", jac=True)
    if not fitted.success:
        raise RuntimeError(fitted.message)
    distances = cdist(qs, xs, "sqeuclidean")
    k = min(64, len(y))
    near = distances <= np.partition(distances, k - 1, axis=1)[:, [k - 1]]
    return {"logistic": expit(qs@fitted.x[:-1]+fitted.x[-1]), "neighbors": (near @ y) / near.sum(1)}


def forecast(donor, receiving):
    if receiving.shape[1] != 20:
        raise ValueError("Requires exactly the first 100 frames")
    state, age = labels(receiving, 4)
    x = features(receiving, 19, age)
    enrolled = np.flatnonzero(np.isfinite(x).all(1))
    records = {"rows": enrolled.tolist(), "forecasts": {}}
    for horizon in HORIZONS:
        current = (state[enrolled, -1] == 0).astype(float)
        predictions = {"unchanged_state": current, "current_prevalence": np.full(len(current), current.mean())}
        for dwell, name in ((1, "memoryless"), (4, "duration")):
            ds, da = labels(donor, dwell)
            rs, ra = labels(receiving, dwell)
            external = transition(ds, da, dwell)
            local = transition(rs, ra, dwell, start=8, prior=external)
            origins = rs[enrolled, -1]*dwell + ra[enrolled, -1]
            for prefix, law in (("donor", external), ("prefix", local)):
                predictions[prefix+"_"+name] = np.linalg.matrix_power(law, horizon)[origins, :dwell].sum(1)
        for prefix, training in (("donor", donor), ("prefix", receiving)):
            for name, p in direct(training, horizon, x[enrolled]).items():
                predictions[prefix+"_"+name] = p
        records["forecasts"][str(horizon)] = {k:v.tolist() for k,v in predictions.items()}
    return records


def freeze(source, prefix):
    donor = read_donor(source)
    observed = load(prefix)
    return {"source_sha256":digest(source), "prefix_sha256":digest(prefix), "model_sha256":digest(Path(__file__)),
            "arms":{arm:forecast(donor, np.asarray(observed[arm], dtype=float)) for arm in ARMS}}


def score(source, locked, checksum):
    if digest(locked) != checksum:
        raise ValueError("Forecast differs from supplied lock")
    frozen, observed = load(locked), read_lo(source, 160)
    scored = {}
    for arm, row in frozen["arms"].items():
        for horizon in HORIZONS:
            target = observed[arm][row["rows"], 19+horizon]
            keep = np.isfinite(target)
            y = (target[keep] < .8)
            metrics = {}
            for method, probs in row["forecasts"][str(horizon)].items():
                p = np.asarray(probs)[keep]
                number = y.sum()
                auc = ((rankdata(p)[y].sum() - number*(number+1)/2)/(number*(len(y)-number))
                       if 0 < number < len(y) else None)
                metrics[method] = {"brier":float(np.mean((p-y)**2)), "auc":auc, "predicted_low":float(p.mean())}
            scored[f"{arm}/{horizon}"] = {"measured":len(y), "enrolled":len(keep), "low":int(y.sum()), "methods":metrics}
    return {"forecast_sha256":checksum, "source_sha256":digest(source), "outcomes":scored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prefix", "freeze", "score"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--locked", type=Path)
    parser.add_argument("--checksum")
    args = parser.parse_args()
    if args.mode == "prefix":
        arrays = read_lo(args.source, 100)
        payload = {k:[[float(v) if np.isfinite(v) else None for v in row] for row in a] for k,a in arrays.items()}
    elif args.mode == "freeze":
        payload = freeze(args.source, args.prefix)
    else:
        payload = score(args.source, args.locked, args.checksum)
    save(args.output, payload)
    print(digest(args.output))
