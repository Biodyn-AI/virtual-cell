"""Issue a three-clock RNA forecast across laboratories using fixed Utrecht training folds."""

import numpy as np

from repeat_rna_splicing_issue import boosted_estimators, conventional_estimators
from repeat_rna_three_clock import NOMINEE as KINETIC_ANCHOR
from repeat_rna_three_clock import check_inputs

SETS = ("full", "instantaneous", "early_only")
MODES = ("direct", "residual")
NOMINEE = "full/residual/equal_blend"


def log_linear(counts, weighted):
    """Fit log fraction against time using all three clocks and predict at clock four."""
    p = (counts[..., 0] + .5)/(counts[..., 1] + 1.)
    weights = counts[...,1].astype(float) if weighted else np.ones_like(p)
    times = np.arange(3)
    mean_t = np.average(np.broadcast_to(times,p.shape),axis=1,weights=weights)
    mean_y = np.average(np.log(p),axis=1,weights=weights)
    centered = times-mean_t[:,None]
    slope = (weights*centered*(np.log(p)-mean_y[:,None])).sum(1)/(weights*centered**2).sum(1)
    return np.exp(np.minimum(0.,mean_y+slope*(4.-mean_t)))


def features(counts, rate, coverage, step, field):
    check_inputs(counts, rate, step)
    p = (counts[...,0]+.5)/(counts[...,1]+1.)
    early = np.column_stack([np.log1p(counts[...,1]),p,np.diff(np.log(p),axis=1),step*rate,coverage])
    names = sorted(field)
    instant = [k for k in names if k.startswith("instant/")]
    inputs = {"early_only":early,"instantaneous":np.column_stack([early,*[field[k] for k in instant]]),
              "full":np.column_stack([early,*[field[k] for k in names]])}
    anchors = {"early_only":field["early/persistence"],"instantaneous":field["instant/cap160/width0.75/median"],
               "full":field[KINETIC_ANCHOR]}
    return inputs, anchors


def fit_rows(train, query, fold):
    fit, take = train["folds"] != fold, query["folds"] == fold
    if not fit.any() or not take.any() or set(train["genes"][fit]) & set(query["genes"][take]):
        raise ValueError("Empty fold or receiving gene in supervised fitting")
    return fit, take


def issue(train, query, fold, kind):
    fit, take = fit_rows(train, query, fold)
    if kind not in ("conventional", "boosted"):
        raise ValueError("Unknown estimator group")
    predictions = {}
    for schema in SETS:
        x, q = train["x_"+schema][fit], query["x_"+schema][take]
        for mode in MODES:
            target = train["y"][fit]
            offset = 0.
            if mode == "residual":
                target = target-train["anchor_"+schema][fit]
                offset = query["anchor_"+schema][take]
            models = conventional_estimators(len(target)) if kind == "conventional" else boosted_estimators()
            prefix = f"{schema}/{mode}/"
            for name, model in models.items():
                predictions[prefix+name] = np.clip(model.fit(x,target).predict(q)+offset,0.,1.)
            if kind == "conventional":
                predictions[prefix+"equal_blend"] = (predictions[prefix+"extra_trees"]+
                                                      predictions[prefix+"hist_absolute_error"])/2
    if kind == "conventional":
        predictions["constant/donor_median"] = np.full(take.sum(),np.median(train["y"][fit]))
    return predictions, take
