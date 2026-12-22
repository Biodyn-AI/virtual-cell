"""Compare frozen RNA forecasts in the two donors' day-zero radial glia."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ucla_npc_score import correlation, digest


def evaluate(measured, predicted, groups, targets):
    rows = []
    for donor, group in enumerate(groups):
        for t, target in enumerate(targets):
            corr = [correlation(measured[donor, t], x) for x in predicted[donor]]
            mismatched = float(np.mean(corr[:t] + corr[t + 1:]))
            error = float(np.mean(np.abs(predicted[donor, t] - measured[donor, t])))
            rows.append(dict(group=group, target=target, mae=error, matched=corr[t],
                             mismatched=mismatched, identity_margin=corr[t] - mismatched))

    def mean_scores(subset):
        return {k: float(np.mean([row[k] for row in subset]))
                for k in ("mae", "matched", "mismatched", "identity_margin")}

    return dict(**mean_scores(rows), groups={d: mean_scores([r for r in rows if r["group"] == d])
                                             for d in groups},
                targets={t: mean_scores([r for r in rows if r["target"] == t]) for t in targets},
                donor_target=rows)


def score(f, obs):
    methods, source_targets, genes = [f[k].astype(str).tolist() for k in ("methods", "targets", "genes")]
    groups, study_targets, symbols = [obs[k].astype(str).tolist() for k in ("groups", "targets", "genes")]
    if (len(groups) != 2 or len(set(groups)) != 2 or set(study_targets) != set(source_targets)
            or len(set(source_targets)) != len(source_targets) or len(study_targets) != len(source_targets)
            or len(set(methods)) != len(methods)):
        raise ValueError("Expected two donors and uniquely labeled matching targets/methods")
    count, nt = obs["n_treated"], obs["n_controls"]
    if count.shape != (2, len(study_targets)) or nt.shape != (2,):
        raise ValueError("Inconsistent count table")
    if (obs["observed"].shape != (2, len(study_targets), len(symbols)) or
            f["predictions"].shape != (len(methods), len(source_targets), len(genes))):
        raise ValueError("Inconsistent observation or prediction dimensions")
    eligible = [t for t in source_targets if (count[:, study_targets.index(t)] >= 10).all()]
    if len(eligible) < 2 or np.any(nt < 10):
        raise ValueError("Require two eligible interventions and two control groups")
    exclude = set(obs["excluded_targets"].astype(str))
    if not set(source_targets) <= exclude:
        raise ValueError("Incomplete direct-target list")
    a, b = Counter(genes), Counter(symbols)
    lookup = {s: i for i, s in enumerate(symbols)}
    fi = [i for i, g in enumerate(genes) if g and g not in exclude and a[g] == b[g] == 1]
    if len(fi) < 2:
        raise ValueError("Insufficient common unique genes")
    oi = [lookup[genes[i]] for i in fi]
    y = obs["observed"][:, [study_targets.index(t) for t in eligible], :][:, :, oi].astype(float)
    x = f["predictions"][:, [source_targets.index(t) for t in eligible], :][:, :, fi].astype(float)
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("Nonfinite values on scored panel")
    values = {m: evaluate(y, np.broadcast_to(x[i], y.shape), groups, eligible)
              for i, m in enumerate(methods)}
    primary = values["npc_calibrated"]
    alternatives = [v for m, v in values.items() if m != "npc_calibrated"]
    win = (primary["mae"] < min(v["mae"] for v in alternatives) - 1e-12 and
           primary["identity_margin"] >= max(v["identity_margin"] for v in alternatives) - 1e-12 and
           all(v["identity_margin"] > 0 for v in primary["groups"].values()))
    return dict(targets=eligible, gene_count=len(fi), primary_wins=bool(win), methods=values,
                measured_other_donor=evaluate(y, y[::-1], groups, eligible),
                counts={g: dict(non_targeting=int(nt[i]), treated={t: int(count[i, j])
                            for j, t in enumerate(study_targets)}) for i, g in enumerate(groups)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("forecast", "observation", "seal", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    seal = json.loads(args.seal.read_text())
    if digest(args.forecast) != seal["forecast_sha256"] or digest(Path(__file__)) != seal["scorer_sha256"]:
        raise ValueError("Forecast or scorer differs from preregistration")
    with np.load(args.forecast, allow_pickle=False) as f, np.load(args.observation, allow_pickle=False) as o:
        out = score(f, o)
    out.update(seal_sha256=digest(args.seal), observation_sha256=digest(args.observation))
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
