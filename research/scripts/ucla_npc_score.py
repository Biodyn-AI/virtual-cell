"""Score sealed two-intervention forecasts on matched UCLA control contrasts."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def correlation(x, y):
    x, y = x - x.mean(), y - y.mean()
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.dot(x, y) / scale) if scale > 1e-12 else 0.0


def metrics(y, prediction_for_group, eligible, groups, targets):
    rows = []
    for g, target in zip(*np.where(eligible)):
        predicted = prediction_for_group(g)
        measured = y[g, target]
        matched = correlation(measured, predicted[target])
        swapped = correlation(measured, predicted[1 - target])
        rows.append(dict(group=groups[g], target=targets[target],
                         mae=float(np.abs(measured - predicted[target]).mean()),
                         matched=matched, swapped=swapped, identity_margin=matched - swapped))
    keys = ("mae", "matched", "swapped", "identity_margin")
    by_target = {target: {k: float(np.mean([r[k] for r in rows if r["target"] == target]))
                          for k in keys} for target in targets}
    return dict(**{k: float(np.mean([v[k] for v in by_target.values()])) for k in keys},
                targets=by_target, groups=rows)


def score(forecast, observation, primary, group_kind):
    targets = forecast["targets"].astype(str).tolist()
    obs_targets = observation["targets"].astype(str).tolist()
    groups = observation["groups"].astype(str).tolist()
    methods = forecast["methods"].astype(str).tolist()
    if (sorted(targets) != ["TCF7L2", "TP53"] or sorted(obs_targets) != sorted(targets)
            or len(set(groups)) != len(groups) or len(set(methods)) != len(methods)):
        raise ValueError("Invalid target, group or method labels")
    if primary not in methods or len(methods) < 2 or group_kind not in ("well", "capture", "study"):
        raise ValueError("Invalid method or observation group type")
    fgenes, ogenes = (a["genes"].astype(str).tolist() for a in (forecast, observation))
    fc, oc = Counter(fgenes), Counter(ogenes)
    excluded = set(observation["excluded_targets"].astype(str))
    if not set(targets) <= excluded:
        raise ValueError("Incomplete direct-target exclusion list")
    genes = [g for g in fgenes if g and fc[g] == oc[g] == 1 and g not in excluded]
    if len(genes) < 2:
        raise ValueError("Insufficient common unique genes")
    oi = {g: i for i, g in enumerate(ogenes)}
    fi = {g: i for i, g in enumerate(fgenes)}
    order = [obs_targets.index(t) for t in targets]
    observed, predictions = observation["observed"], forecast["predictions"]
    if (observed.shape != (len(groups), 2, len(ogenes))
            or predictions.shape != (len(methods), 2, len(fgenes))):
        raise ValueError("Expression dimensions do not match axes")
    y = np.asarray(observed[:, order, :][:, :, [oi[g] for g in genes]], dtype=float)
    forecasts = np.asarray(predictions[:, :, [fi[g] for g in genes]], dtype=float)
    n_treated, n_controls = observation["n_treated"], observation["n_controls"]
    if n_controls.shape == (len(groups),):
        n_controls = np.broadcast_to(n_controls[:, None], (len(groups), 2))
    if n_controls.shape != (len(groups), 2) or n_treated.shape != n_controls.shape:
        raise ValueError("Cell counts do not match group and target axes")
    eligible = ((n_treated >= 10) & (n_controls >= 10))[:, order]
    if np.any(eligible.sum(axis=0) == 0):
        raise ValueError("Each target requires an eligible treated/control group")
    if not np.isfinite(y[eligible]).all() or not np.isfinite(forecasts).all():
        raise ValueError("Nonfinite eligible measurement or forecast")
    scores = {m: metrics(y, lambda group: forecasts[i], eligible, groups, targets)
              for i, m in enumerate(methods)}
    reference = None
    if group_kind == "well" and (eligible.sum(axis=0) >= 2).all():
        def other_wells(group):
            keep = eligible.copy()
            keep[group] = False
            return np.array([y[keep[:, t], t].mean(axis=0) for t in range(2)])
        reference = metrics(y, other_wells, eligible, groups, targets)
    alternatives = [m for m in methods if m != primary]
    best_error = min(scores[m]["mae"] for m in alternatives)
    best_identity = max(scores[m]["identity_margin"] for m in alternatives)
    current = scores[primary]
    counts = {g: {t: {"treated": int(n_treated[i, j]), "controls": int(n_controls[i, j])}
                  for j, t in enumerate(obs_targets)} for i, g in enumerate(groups)}
    return dict(primary=primary, group_kind=group_kind, counts=counts, gene_count=len(genes),
                gene_axis_sha256=hashlib.sha256("\n".join(genes).encode()).hexdigest(),
                primary_wins_both=bool(current["mae"] < best_error - 1e-12 and
                                       current["identity_margin"] > max(0, best_identity) + 1e-12),
                methods=scores, reference=reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("forecast", "observation", "seal", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--group-kind", choices=("well", "capture", "study"), required=True)
    args = parser.parse_args()
    seal = json.loads(args.seal.read_text())
    if digest(args.forecast) != seal["forecast_sha256"] or digest(Path(__file__)) != seal["scorer_sha256"]:
        raise ValueError("Forecast or scorer differs from its pre-observation seal")
    with np.load(args.forecast, allow_pickle=False) as f, np.load(args.observation, allow_pickle=False) as obs:
        result = score(f, obs, seal["primary"], args.group_kind)
    result.update(seal_sha256=digest(args.seal), observation_sha256=digest(args.observation))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
