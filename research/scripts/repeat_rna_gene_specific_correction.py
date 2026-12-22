"""Check whether gene-specific RNA predictions beat a common shift on top of each early forecast."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def fixed_bins(values):
    return np.searchsorted(np.quantile(values,[.2,.4,.6,.8]), values)


def diagnose(study, panel_name):
    with np.load(study/'issued.npz') as z:
        ids = z['ids']
        methods = dict(zip(z['names'],z['values'].T))
    with np.load(study/(panel_name+'.npz')) as z:
        loc = {g:i for i,g in enumerate(z['genes'])}
        early = z['early'][[loc[g] for g in ids]]
    held = json.loads((study/'held/scores.json').read_text())
    path = study/'held/counts.npz'
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest() == held['counts']
    with np.load(path) as z:
        loc = {g:i for i,g in enumerate(z['genes'])}
        counts = z['counts'][[loc[g] for g in ids]].sum(axis=1)
    keep = counts[:,1]>0
    y = counts[keep,0]/counts[keep,1]
    measured = methods['ridge_residual']
    actual = float(np.abs(measured[keep]-y).mean())
    np.testing.assert_allclose(actual,held['panels']['primary']['metrics']['ridge_residual']['mae'],rtol=0,atol=1e-12)
    # Match the most recent measured fraction and its read precision before changing gene assignments.
    groups = 5*fixed_bins(methods['carry']) + fixed_bins(early[:,1,:,1].sum(axis=1))
    blocks = [np.flatnonzero(groups==g) for g in np.unique(groups)]
    output = {}
    for anchor_name in ('carry','physical'):
        anchor = methods[anchor_name]
        delta = measured - anchor
        rng = np.random.default_rng(126049)
        loss = []
        for _ in range(1000):
            order = np.arange(len(ids))
            for ix in blocks:
                order[ix] = rng.permutation(ix)
            forecast = np.clip(anchor+delta[order],0,1)
            loss.append(np.abs(forecast[keep]-y).mean())
        common = np.clip(anchor+np.median(delta),0,1)
        output[anchor_name] = dict(common_mae=float(np.abs(common[keep]-y).mean()),
                                   shuffled_median=float(np.median(loss)),shuffled_interval=np.quantile(loss,[.025,.975]).tolist(),
                                   shuffles_at_least_as_accurate=int((np.array(loss)<=actual).sum()))
    return dict(observed=int(keep.sum()),eligible=len(ids),ridge_mae=actual,draws=1000,scored_sources=held['counts'],
                occupied_strata=len(blocks),single_gene_strata=sum(len(b)==1 for b in blocks),anchors=output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path)
    p.add_argument('panel_name')
    p.add_argument('destination',type=Path)
    args = p.parse_args()
    args.destination.write_text(json.dumps(diagnose(args.study,args.panel_name),indent=2)+'\n')

