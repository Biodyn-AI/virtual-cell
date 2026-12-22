"""Freeze and test prospective risk scores for count loss in initially rising cultures."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from count_live_transfer import live_screens
from count_live_transfer_challenge import fit_logit, apply_logit
from count_warning import (FILES, budget_metrics, future_loss, other_screens, prefix, read_assay)
from death_benchmark_counts import HARVARD
from decline_balance_source import read_march
from lineage_clock import load, save

LANDMARKS = {44: 32, 68: 56}
COLUMNS = {"slope16": (0,), "slope8": (1,), "relative16": (2,), "count": (3,),
           "growth_vehicle_count": (0, 4, 3)}


def strict_prefix(t, y, origin):
    end = np.searchsorted(t, origin, side="right")
    return bool(end >= 3 and t[0] <= origin - 16 and np.all(np.diff(y[end-3:end]) >= 0)
                and y[end-1] >= np.interp(origin - 16, t[:end], y[:end]))


def persists(t, y, origin, start):
    """Use a distinct measurement after both supporting observations of the endpoint."""
    end = origin + 24
    next_ix = np.searchsorted(t, end) + 1
    if next_ix >= len(t) or t[next_ix] - end > 20:
        return None
    return bool(y[next_ix] <= .7 * start)


def xrow(p, vehicle_growth):
    net = p["early"] + p["late"]
    return [net, p["late"], net - vehicle_growth, float(np.log2(p["start"] + 1)), vehicle_growth]


def vehicle_at(t, y, origin):
    history = prefix(t, y, origin)
    return history["early"] + history["late"] if history else None


def freeze(raw, output):
    train = []
    for line, (time, compounds, vehicle) in live_screens(raw).items():
        for drug, counts in sorted(compounds.items()):
            for clock in LANDMARKS.values():
                p = prefix(time, counts, clock)
                if not p or not p["eligible"]:
                    continue
                event = future_loss(time, counts, p["origin"], p["start"])
                v = vehicle_at(time, vehicle, p["origin"])
                if event is not None and v is not None:
                    train.append(dict(screen="Stanford", line=line, drug=drug, x=xrow(p, v),
                                      event=event, clock=clock))
    all_names = {"Harvard": set(HARVARD)}
    for screen in FILES:
        all_names[screen] = {d for _, _, d, dose, _ in read_assay(raw, screen) if dose > 0}
    bank = {}
    for screen,names in all_names.items():
        donor = other_screens(train, screen, names)
        bank[screen] = {}
        for clock in LANDMARKS.values():
            subset = [r for r in donor if r["clock"] == clock]
            x = np.array([r["x"] for r in subset])
            y = np.array([r["event"] for r in subset])
            models = {name: [part.tolist() for part in fit_logit(x[:, columns], y)]
                      for name, columns in COLUMNS.items()}
            bank[screen][str(clock)] = dict(models=models, prevalence=(y.sum()+.5)/(len(y)+1),
                                           n=len(y), events=int(y.sum()), held_names=sorted(names))
    save(output,bank)


def probabilities(bank, features):
    matrix = np.array(features, ndmin=2)
    scores = {k: float(apply_logit(tuple(map(np.asarray, bank["models"][k])), matrix[:, c])[0])
              for k,c in COLUMNS.items()}
    return dict(scores, prevalence=bank["prevalence"], half_absolute_relative=(scores["slope16"]+scores["relative16"])/2)


def receiving_rows(raw, screen, bank):
    curves = {}
    controls = defaultdict(list)
    if screen == "Harvard":
        for accession in (1408, 1409, 1410):
            for (drug,dose), plates in read_march(raw,accession).items():
                for plate,t,values in plates:
                    group = f"{accession}/{plate}"
                    curves[group,"MCF10A",drug,dose,f"{drug}/{dose}"] = (t,values[:,0])
                    if group not in controls:
                        controls[group].append((t, values[:,1]))
    else:
        curves = read_assay(raw, screen)
        for (plate, _, _, dose, _), pair in curves.items():
            if dose == 0:
                controls[plate].append(pair)
    rows = []
    median = {}
    for (plate,line,drug,dose,well),(t,y) in curves.items():
        if dose <= 0:
            continue
        for clock,source_clock in LANDMARKS.items():
            p = prefix(t, y, clock)
            if not p or not p["eligible"]:
                continue
            key = (plate,p["origin"])
            if key not in median:
                values = [vehicle_at(tc, yc, p["origin"]) for tc,yc in controls[plate]]
                vals = [v for v in values if v is not None]
                median[key] = None if not vals else float(np.median(vals))
            if median[key] is None:
                continue
            # The complete prefix and probabilities are assembled before either endpoint is read.
            prob = probabilities(bank[str(source_clock)], xrow(p,median[key]))
            event = future_loss(t, y, p["origin"], p["start"])
            if event is None:
                continue
            rows.append(dict(plate=plate, line=line, drug=drug, dose=dose, well=well, clock=clock,
                             origin=p["origin"], start=p["start"], strict=strict_prefix(t,y,p["origin"]),
                             p=prob, event=event, persistent=persists(t,y,p["origin"],p["start"])))
    return rows


def block_ci(rows, group, repeats=500):
    levels = sorted({r[group] for r in rows})
    event_groups = len({r[group] for r in rows if r["event"]})
    if event_groups < 3 or len(levels) < 3:
        return dict(blocks=len(levels), positive_blocks=event_groups)
    y = np.array([r["event"] for r in rows])
    probs = np.array([r["p"]["slope16"] for r in rows])
    order = np.argsort(-probs)
    ends = np.r_[np.flatnonzero(np.diff(probs[order])!=0), len(rows)-1]
    indices = np.array([levels.index(r[group]) for r in rows])[order]
    y = y[order]
    models = sorted(rows[0]["p"])
    losses = np.array([[(r["p"][m]-r["event"])**2 for m in models] for r in rows])[order]
    rng = np.random.default_rng(7280)
    deltas, rank_delta = [], []
    for _ in range(repeats):
        weights = np.bincount(rng.integers(len(levels), size=len(levels)), minlength=len(levels))[indices]
        means = weights @ losses / weights.sum()
        deltas.append(means[models.index("slope16")] - means)
        positives = np.cumsum(weights*y)[ends]
        if positives[-1]:
            count = np.cumsum(weights)[ends]
            ap = np.sum(np.diff(np.r_[0,positives]) * positives / np.maximum(1,count))/positives[-1]
            rank_delta.append(ap - positives[-1]/count[-1])
    ci = np.percentile(deltas,[2.5,97.5],axis=0).T.tolist()
    return dict(blocks=len(levels),positive_blocks=event_groups, brier_vs=dict(zip(models,ci)),
                ap_over_prevalence=np.percentile(rank_delta,[2.5,97.5]).tolist(),rank_draws=len(rank_delta))


def summary(rows):
    y = [r["event"] for r in rows]
    follow = [r for r in rows if r["event"] and r["persistent"] is not None]
    both = [r for r in rows if r["persistent"] is not None]
    persistent_y = [r["event"] and r["persistent"] for r in both]
    return dict(n=len(rows),events=sum(y), confirmed=sum(r["persistent"] for r in follow),
                confirmable=len(follow), metrics={k:budget_metrics([r["p"][k] for r in rows],y)
                                                  for k in sorted(rows[0]["p"])},
                confirmed_wells=len(both), persistent_metrics=({k:budget_metrics([r["p"][k] for r in both],persistent_y)
                                            for k in sorted(rows[0]["p"])} if both else {}),
                uncertainty={g:block_ci(rows,g) for g in ("drug","plate")})


def score(raw, bank_path, output):
    bank = load(bank_path)
    scores = {}
    for s in bank:
        rows = receiving_rows(raw,s,bank[s])
        by = {}
        for clock in LANDMARKS:
            panel = [r for r in rows if r["clock"] == clock]
            strict = [r for r in panel if r["strict"]]
            if panel:
                by[str(clock)] = {"all":summary(panel),"strict":summary(strict) if strict else None}
        scores[s] = dict(rows=rows,clocks=by)
    save(output,scores)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for name in ("freeze","score"):
        command=sub.add_parser(name)
        command.add_argument("raw",type=Path)
        if name=="score":
            command.add_argument("bank",type=Path)
        command.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.action=="freeze":
        freeze(args.raw,args.output)
    else:
        score(args.raw,args.bank,args.output)
