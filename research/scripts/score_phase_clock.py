"""Compare sealed cell-cycle forecasts with complete-cell endpoints in the independent Liu study."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from phase_clock_transfer import liu_cycles, write_json


def metrics(observed, predicted, horizon):
    remaining, probability = np.transpose(predicted)
    y = (observed <= horizon).astype(int)
    positive = int(sum(y))
    auc = None
    if 0 < positive < len(y):
        ranks = rankdata(probability)
        auc = float((sum(ranks[y == 1]) - positive * (positive + 1) / 2) / (positive * (len(y) - positive)))
    return {"mae_h": float(np.mean(abs(remaining - observed))), "brier": float(np.mean((probability - y) ** 2)),
            "auc": auc, "mean_predicted_risk": float(np.mean(probability))}


def score(frozen, receiver, expected):
    digest = hashlib.sha256(frozen.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError("Forecast digest differs from the lock")
    receipt = json.loads(gzip.decompress(frozen.read_bytes()))
    output = {}
    for line, idx, phases, n in liu_cycles(receiver):
        output[line] = {}
        for clock, locked in receipt["forecasts"][line].items():
            t = int(clock)
            future = phases.sum(axis=1) - t
            eligible = future > 0
            if not np.array_equal(idx[eligible], locked["ids"]):
                raise ValueError("At-risk cell identities differ")
            truth = future[eligible]
            methods = {k: metrics(truth, pairs, receipt["hours_ahead"]) for k, pairs in locked["outputs"].items()}
            primary = "adapted_independent_empirical"
            competitors = [k for k in methods if k != primary]
            best = {stat: min(competitors, key=lambda k: methods[k][stat]) for stat in ("mae_h", "brier")}
            # Paired single-cell intervals condition on the sampled studies and the frozen fits.
            rng = np.random.default_rng(27)
            prim = np.array(locked["outputs"][primary])
            intervals = {}
            for stat, alt in best.items():
                pred = np.array(locked["outputs"][alt])
                diff = (abs(pred[:, 0] - truth) - abs(prim[:, 0] - truth) if stat == "mae_h" else
                        ((pred[:, 1] - (truth <= 6)) ** 2 - (prim[:, 1] - (truth <= 6)) ** 2))
                draws = [np.mean(rng.choice(diff, len(diff))) for _ in range(1200)]
                intervals[stat] = np.quantile(draws, [.025, .975]).tolist()
            output[line][clock] = {"source_rows": n, "complete": len(idx), "at_risk": len(truth),
                                   "events": int(sum(truth <= 6)), "methods": methods, "strongest_other": best,
                                   "paired_gain_95": intervals, "realized_remaining_h": truth.tolist()}
    return {"forecast_sha256": digest, "receiver_sha256": hashlib.sha256(receiver.read_bytes()).hexdigest(),
            "results": output}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen", "receiver", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--expected", required=True)
    args = p.parse_args()
    write_json(args.output, score(args.frozen, args.receiver, args.expected))
