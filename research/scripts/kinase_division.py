"""Predict division from a cell's ERK and AKT reporter measurements."""
import argparse
import json
from pathlib import Path
from random import Random

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.stats import rankdata


def split_indices(n):
    order = np.random.RandomState(42).permutation(n)
    cutoff = int(np.ceil(.2 * n))
    return order[cutoff:], order[:cutoff]


def recordings(directory, dose, partition):
    signals, labels, series, identifiers = [], [], [], []
    for fate, label in (("divided", 1), ("undivided", 0)):
        batches, groups, ids = [], [], []
        for group in ("fig2", "figs3"):
            folder = directory / "data/raw/mcf10a" / dose / group / fate
            trace = np.stack([np.genfromtxt(folder / (k + "Ratio.csv"), delimiter=",") for k in ("ERK", "Akt")], axis=1)
            batches.append(trace)
            groups.extend([group] * len(trace))
            ids.extend([f"{group}/{fate}/{i}" for i in range(len(trace))])
        x = np.concatenate(batches)
        subset = np.arange(len(x)) if partition == "all" else split_indices(len(x))[0 if partition == "train" else 1]
        signals.append(x[subset])
        labels.extend([label] * len(subset))
        series.extend(np.asarray(groups)[subset])
        identifiers.extend(np.asarray(ids)[subset])
    return np.concatenate(signals), np.asarray(labels), np.asarray(series), np.asarray(identifiers)


def mean_pad(x):
    centers = np.nanmean(x, axis=2, keepdims=True)
    if not np.isfinite(centers).all():
        raise ValueError("Missing entire reporter trace")
    return np.where(np.isfinite(x), x, centers)


def landmark(x):
    # The source 8.5–40 h interval is MATLAB frames 40:166. At 15 min per
    # frame this places the nominal stimulus at zero-based index 5.
    end = 5 + 12 * 4
    keep = np.isfinite(x[:, :, end]).all(axis=1)
    return mean_pad(x[keep, :, :end + 1]), keep


def prepare(x, y, task, training_lengths=None):
    if task == "12h":
        values, keep = landmark(x)
        return values, keep, []
    if task != "published":
        raise ValueError("Unknown recording protocol")
    records = x.copy()
    lengths = np.isfinite(x[y == 1]).sum(axis=2).T
    # Match Bennett et al.: negatives only, separate generators per reporter, and
    # one common ERK training-length distribution for both receiving reporters.
    for channel in (0, 1):
        ref = lengths[channel] if training_lengths is None else training_lengths
        used = Random(111).choices(ref, k=int(sum(y == 0)))
        for row, n in zip(np.flatnonzero(y == 0), used):
            records[row, channel, n:] = np.nan
    return mean_pad(records), np.ones(len(records), dtype=bool), lengths[0].tolist()


def features(traces, kind):
    x = np.asarray(traces, dtype=float)
    if x.ndim != 3 or x.shape[1] != 2 or x.shape[2] < 5 or not np.isfinite(x).all():
        raise ValueError("Expected finite paired ERK and AKT traces")
    if kind == "median":
        # The original median-activity study used 8.5–40 hours. The landmark
        # baseline gets the same window through the last available sample.
        return np.median(x[:, :, 39:166], axis=2)
    if kind == "haar":
        extra = (-x.shape[2]) % 8
        padded = np.pad(x, ((0, 0), (0, 0), (0, extra)), mode="edge")
        return padded.reshape(len(x), 2, -1, 8).mean(axis=3).reshape(len(x), -1)
    blocks = np.array_split(x[:, :, 5:], 8, axis=2)
    baseline = np.median(x[:, :, :5], axis=2)
    levels = np.stack([np.mean(b, axis=2) for b in blocks], axis=2)
    if kind == "level":
        return np.column_stack([baseline, levels.reshape(len(x), -1)])
    if kind != "relative":
        raise ValueError("Unknown feature set")
    change = levels - baseline[:, :, None]
    trends = np.stack([b[:, :, -min(3, b.shape[2] // 2):].mean(axis=2) -
                       b[:, :, :min(3, b.shape[2] // 2)].mean(axis=2) for b in blocks], axis=2)
    spread = np.stack([b.std(axis=2) for b in blocks], axis=2)
    return np.column_stack([baseline, levels.reshape(len(x), -1), change.reshape(len(x), -1),
                            (change[:, 0] * change[:, 1]), trends.reshape(len(x), -1), spread.reshape(len(x), -1)])


def fit(features_in, y, penalty, kernel):
    x = np.asarray(features_in, dtype=float)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1.e-9] = 1
    z = (x - mean) / scale
    model = {"mean": mean.tolist(), "scale": scale.tolist()}
    if kernel:
        ix = np.random.RandomState(71).permutation(len(z))[:96]
        centers = z[ix]
        distances = cdist(z, centers, "sqeuclidean")
        width = max(float(np.median(distances)), 1.e-6)
        z = np.column_stack([z, np.exp(-distances / width)])
        model.update(centers=centers.tolist(), width=width)
    z = np.column_stack([np.ones(len(z)), z])
    if not 0 < np.mean(y) < 1:
        raise ValueError("Training requires both fates")

    def objective(beta):
        logit = z @ beta
        loss = np.sum(np.logaddexp(0, logit) - y * logit) + penalty * (beta[1:] @ beta[1:]) / 2
        grad = (expit(logit) - y) @ z
        grad[1:] += penalty * beta[1:]
        return loss, grad

    opt = minimize(objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 1200, "ftol": 1.e-12})
    if not opt.success:
        raise RuntimeError(opt.message)
    model["beta"] = opt.x.tolist()
    return model


def infer(features_in, model):
    z = (np.asarray(features_in) - model["mean"]) / model["scale"]
    if "centers" in model:
        kernel = np.exp(-cdist(z, model["centers"], "sqeuclidean") / model["width"])
        z = np.column_stack([z, kernel])
    return expit(model["beta"][0] + z @ model["beta"][1:])


def auc(y, predictions):
    y = np.asarray(y, dtype=bool)
    n = y.sum()
    if n == 0 or n == len(y):
        raise ValueError("AUC needs both fates")
    ranks = rankdata(predictions)
    return float((ranks[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def f1(y, called):
    return float(2 * np.sum(y * called) / max(1, sum(y) + sum(called)))


def predict_sequence(traces, frozen, method="observer"):
    spec = frozen["models"][method]
    return infer(features(traces, spec["feature_set"]), spec["model"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path)
    cli.add_argument("trace", type=Path, help="JSON with ERK and AKT arrays, at 15-minute intervals from one hour before stimulation")
    args = cli.parse_args()
    import gzip
    with gzip.open(args.weights, "rt") as stream:
        frozen = json.load(stream)["tasks"]["12h"]
    obs = json.loads(args.trace.read_text())
    pairs = np.array([[obs["ERK"], obs["AKT"]]], dtype=float)
    if pairs.shape[-1] < 54:
        cli.error("Supply 54 readings per channel through the 12-hour landmark")
    values, keep = landmark(pairs)
    if not keep[0]:
        cli.error("Both reporters must be present at the landmark")
    print(json.dumps({"score": float(predict_sequence(values, frozen)[0]),
                      "decision_threshold": frozen["models"]["observer"]["threshold"]}))
