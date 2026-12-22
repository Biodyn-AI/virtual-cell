"""Test a prespecified external donor's current and delayed reporter readouts on Arora."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from daughter_reporter_history import probabilities
from lineage_clock import load, save
from mammary_clock_external import sha
from rb_inheritance_transfer import metrics


HISTORY_SHA = "f1bce87ee3b5f275f75fb963e74c10ace68e9f5309ded284395298ba6bd2e13f"


def compare(source_rows,model):
    rows = [dict(r,prior_cdk2=r["cdk2_prior"],hour=0,active=False) for r in source_rows
            if r["cdk2"] is not None and r["cdk2_prior"] is not None]
    pred = probabilities(rows,model)
    y = np.array([r["event"] for r in rows],bool)
    ages = np.array([r["age"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    by_age = {str(h):{k:metrics(y[ages==h],p[ages==h]) for k,p in pred.items()} for h in np.unique(ages)}
    # Comparable pairs must have identical age, phenotype, and opposite fates.
    pairs, correct = 0, defaultdict(float)
    for h in np.unique(ages):
        for g in np.unique(groups):
            picked=(ages==h)&(groups==g)
            yes,no = picked&y,picked&~y
            pairs += int(yes.sum()*no.sum())
            for k,pr in pred.items():
                differences=pr[yes,None]-pr[None,no]
                correct[k]+=np.count_nonzero(differences>0)+.5*np.count_nonzero(differences==0)
    rng=np.random.default_rng(28514656)
    intervals={}
    for baseline,candidate in (("age","level"),("level","velocity")):
        change=(y-pred[baseline])**2-(y-pred[candidate])**2
        gain_sums, totals = np.zeros(2000),np.zeros(2000)
        for g in np.unique(groups):
            identities=sorted({r["id"] for r in rows if r["group"]==g})
            per_cell=[[i for i,r in enumerate(rows) if r["id"]==c] for c in identities]
            sums=np.array([change[ix].sum() for ix in per_cell]); counts=np.array([len(ix) for ix in per_cell])
            samples=rng.integers(0,len(sums),size=(2000,len(sums)))
            gain_sums+=sums[samples].sum(axis=1);totals+=counts[samples].sum(axis=1)
        intervals[f"{baseline}_to_{candidate}"]=np.quantile(gain_sums/totals,[.025,.975]).tolist()
    return {"n":len(rows),"events":int(y.sum()),"cells":len({r["id"] for r in rows}),
            "all":{k:metrics(y,p) for k,p in pred.items()},"by_age":by_age,
            "matched_age_and_phenotype_pairs":pairs,"matched_auc":{k:v/pairs for k,v in correct.items()} if pairs else {},
            "brier_gain_intervals":intervals,
            "predictions":[{"id":r["id"],"age":r["age"],"event":r["event"],"probabilities":{k:float(p[i]) for k,p in pred.items()}} for i,r in enumerate(rows)]}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("ledger","history","output"):
        cli.add_argument(k,type=Path)
    a=cli.parse_args()
    if sha(a.history)!=HISTORY_SHA:
        raise ValueError("Unexpected donor coefficients")
    ledger=load(a.ledger)
    bundles={"primary":ledger["rows"],**ledger["alternate_labels"]}
    save(a.output,{"ledger_sha256":sha(a.ledger),"history_sha256":HISTORY_SHA,
                   "scenarios":{k:compare(rows,load(a.history)["min"]) for k,rows in bundles.items()}})
