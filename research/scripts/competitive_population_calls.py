"""Measure how often the frozen cell renderers declare genes differentially expressed."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control

from competitive_crispri import dump
from competitive_luan import index


def call_fraction(p):
    calls=false_discovery_control(p.ravel()).reshape(p.shape)<.05
    return dict(total=int(calls.sum()),fraction=float(calls.mean()),
                target_fraction_quantiles=np.quantile(calls.mean(axis=1),[.1,.5,.9]).tolist())


def summarize(predicted,truth,out,correction=None,predicted_precision=None):
    with np.load(predicted) as pred,np.load(truth) as real:
        targets=pred["targets"].tolist(); genes=pred["genes"].tolist()
        ix=np.ix_(index(real["targets"],targets),index(real["genes"],genes))
        p=real["p"] if correction is None else real["p_real"]
        if correction is not None:
            with np.load(correction) as patch:p.ravel()[patch["i_real"]]=patch["p_real"]
        stats={"observed":call_fraction(p[ix])}
        for m in pred["methods"].tolist():
            p=pred["p_"+m]
            if predicted_precision is not None:
                with np.load(predicted_precision) as patch:p.ravel()[patch["i_"+m]]=patch["p_"+m]
            stats[m]=call_fraction(p)
    dump(out,dict(targets=len(targets),genes=len(genes),family=len(targets)*len(genes),calls=stats))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("predicted","truth","out"):cli.add_argument(key,type=Path)
    cli.add_argument("--correction",type=Path)
    cli.add_argument("--predicted-precision",type=Path)
    summarize(**vars(cli.parse_args()))
