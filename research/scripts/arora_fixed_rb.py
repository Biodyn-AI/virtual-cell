"""Evaluate a frozen Min RB observation model on complete Arora cell tracks."""
import argparse
from pathlib import Path

import numpy as np

from daughter_reporter_history import probabilities
from lineage_clock import load, save
from mammary_clock_external import prepare, sha
from rb_conditioned import PARENT, equilibrium, predict
from rb_inheritance_transfer import metrics

FROZEN = {
    "rb_conditioned_frozen": "4f3ce2dfe401e7a15db06fc56653df990766992183a3745c6e03fdb066c444a8",
    "rb_conditioned_controls_frozen": "e9b62644364899f435290a11f8cfeaa9d3d50069fedd5305d87cf3a85c584f24",
    "rb_independent_wildtype": "dcc4e34f04c59b975ddfb80b9a6147f593391e4fbada4b0a21bf211895ba8263",
    "daughter_reporter_history_frozen": "f1bce87ee3b5f275f75fb963e74c10ace68e9f5309ded284395298ba6bd2e13f",
}
LEDGERS = {
    "mammary": "fc0002c14f8eb11b652ecde7e0de7188b248fa68082de9517920b76c2de420c7",
    "retinal": "4218fda86798f044f860ad9064ae443d31645b360883469d796226e5e9e0bc98",
}
CANDIDATE = "direct_plus_native_rel"


def state_reference(curves, published):
    if curves["parent_model_sha256"] != PARENT or curves["p21_knockout"] or curves["hours"][0] != 0:
        raise ValueError("Expected prepared wild-type trajectory starting at hour zero")
    h, m = (curves["arms"]["DMSO"][name][0] for name in ("pRBpp", "pRBp"))
    if list(published) != [h, m]:
        raise ValueError("Native reference differs from frozen Min calibration")
    return h, m


def paired_inputs(rows):
    keep = [r for r in rows if r["cdk2"] is not None and r["cdk2_prior"] is not None]
    # Separate forecast-time covariates from outcomes and phenotype labels.
    features = [dict(age=r["age"], cdk2=r["cdk2"], prior_cdk2=r["cdk2_prior"],
                     hour=0, active=False) for r in keep]
    return keep, features


def bootstrap_gains(groups, ids, labels, estimates, candidate):
    names = list(estimates)
    loss = np.column_stack([(estimates[name] - labels)**2 for name in names])
    delta = loss - loss[:, [names.index(candidate)]]
    rng = np.random.default_rng(28514656)
    draws = np.zeros((5000, len(names)))
    counts = np.zeros(len(draws))
    for group in sorted(set(groups)):
        members = sorted(set(ids[groups == group]))
        per_cell = np.array([delta[ids == cell].sum(axis=0) for cell in members])
        visits = np.array([np.sum(ids == cell) for cell in members])
        indices = rng.integers(0, len(members), size=(len(draws), len(members)))
        draws += per_cell[indices].sum(axis=1)
        counts += visits[indices].sum(axis=1)
    ci = np.quantile(draws / counts[:, None], [.025, .975], axis=0)
    return {name: {"gain": float(delta[:,j].mean()), "ci95": ci[:,j].tolist()}
            for j,name in enumerate(names)}


def assess(rows, inputs, curves, model, controls, history, h, m):
    full = predict(inputs, "DMSO", curves, model)
    alt = predict(inputs, "DMSO", curves, controls)
    estimate = {k: full[k] for k in ("age", "direct", "native_rel", "native_half",
                                      "mass_action", CANDIDATE)}
    estimate.update({k: alt[k] for k in ("direct_plus_mass_action", "direct_plus_log_reporter",
                                          "direct_plus_fixed_state")})
    estimate.update({"history_" + k: p for k,p in probabilities(inputs,history).items()})
    if not np.array_equal(estimate[CANDIDATE], estimate["direct_plus_fixed_state"]):
        raise ValueError("The shared culture state ought to give exactly the fixed-state predictions")
    if not np.array_equal(estimate["native_rel"], full["native_abs"]):
        raise ValueError("Relative and absolute projected states should coincide here")
    names = list(estimate)
    y = np.array([r["event"] for r in rows], dtype=bool)
    age = np.array([r["age"] for r in rows])
    ids = np.array([r["id"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    group_scores = {group: {k:metrics(y[groups==group],p[groups==group]) for k,p in estimate.items()}
                    for group in sorted(set(groups))}
    age_scores = {int(a): {k:metrics(y[age==a],p[age==a]) for k,p in estimate.items()}
                  for a in np.unique(age)}
    n_pairs = 0
    ranks = dict.fromkeys(names,0.)
    for g in np.unique(groups):
        for a in np.unique(age):
            block = (groups==g) & (age==a)
            pos, neg = block & y, block & ~y
            n_pairs += int(pos.sum()*neg.sum())
            for k,p in estimate.items():
                diff = p[pos,None] - p[None,neg]
                ranks[k] += np.count_nonzero(diff>0) + .5*np.count_nonzero(diff==0)
    scores = {}
    for k,p in estimate.items():
        bands = np.minimum(4,(p*5).astype(int))
        reliability = [{"lower":i/5, "upper":(i+1)/5, "n":int(np.sum(bands==i)),
                        "predicted":float(p[bands==i].mean()), "observed":float(y[bands==i].mean())}
                       for i in range(5) if np.any(bands==i)]
        scores[k] = {**metrics(y,p), "calibration_bias":float(p.mean()-y.mean()),
                     "calibration_bands":reliability, "matched_auc":float(ranks[k]/n_pairs)}
    s = np.array([r["cdk2"] for r in inputs])
    setup = model["setup"]
    projected = equilibrium(h,m,np.clip(s,.0001,2.5)/setup["reference"],setup["kinetics"])
    return {"n":len(rows), "cells":len(set(ids)), "events":int(y.sum()), "observed":float(y.mean()),
            "matched_pairs":n_pairs, "all":scores, "by_age":age_scores, "by_group":group_scores,
            "brier_gain_intervals":bootstrap_gains(groups,ids,y,estimate,CANDIDATE),
            "clamped_signals":int(np.sum((s<.0001)|(s>2.5))),
            "predictions":[{**{key:r[key] for key in ("id","group","age","end_hours","event","cdk2","cdk2_prior")},
                            "projected_hyper_nM":float(projected[i]),
                            "probabilities":{k:float(p[i]) for k,p in estimate.items()}}
                           for i,r in enumerate(rows)]}


def run(raw, saved, out):
    models = {}
    for name,digest in FROZEN.items():
        path = saved/(name+".json.gz")
        if sha(path)!=digest:
            raise ValueError(f"Unrecognized frozen input {name}")
        models[name] = load(path)
    model = models["rb_conditioned_frozen"]
    controls = models["rb_conditioned_controls_frozen"]
    curves = models["rb_independent_wildtype"]
    history = models["daughter_reporter_history_frozen"]["min"]
    h, m = state_reference(curves, model["setup"]["donor_state"])
    if model["setup"] != controls["setup"] or model["native_sha256"] != FROZEN["rb_independent_wildtype"]:
        raise ValueError("Incompatible frozen donor calibrations")
    for cohort,expected in LEDGERS.items():
        ledger = prepare(raw, cohort == "retinal")
        audit = out/("arora_rb_" + cohort + "_observed.json.gz")
        save(audit,ledger)
        if sha(audit)!=expected:
            raise ValueError(f"Receiver landmarks differ from previously scored {cohort} cohort")
        scenarios = {}
        for scenario, raw_rows in {"primary":ledger["rows"],**ledger["alternate_labels"]}.items():
            rows, features = paired_inputs(raw_rows)
            scenarios[scenario] = assess(rows,features,curves,model,controls,history,h,m)
        save(out/("arora_rb_" + cohort + "_scores.json.gz"),
             {"cohort":cohort,"ledger_sha256":expected,"model_sha256":FROZEN,
              "source_sha256":ledger["source_sha256"],"aliases":ledger["exact_duplicate_aliases"],
              "reference_hyper_nM":h,"reference_mono_nM":m,"presumed_response_bounds_nM":[0,h+m],
              "scenarios":scenarios})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("raw","saved","out"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    run(args.raw,args.saved,args.out)
