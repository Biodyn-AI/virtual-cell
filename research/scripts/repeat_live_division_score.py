"""Score recorded two-hour binary divisions, conditional on the observed preparations."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def certified_interval(differences, alpha):
    """Bound the tails of the conditional bootstrap for the reselected minimum.

    For a handful of wells enumerate cluster multiplicities
    exactly. Larger experiments use the empirical moment generating function
    for each mean of n independent draws from n recorded clusters.
    """
    from itertools import combinations_with_replacement
    from math import factorial
    from scipy.special import logsumexp

    n, rivals = differences.shape
    if n <= 7:
        counts = np.array([np.bincount(selected, minlength=n) for selected
                           in combinations_with_replacement(range(n), n)])
        minimum = (counts @ differences / n).min(axis=1)
        masses = factorial(n) / np.prod(np.array([factorial(i) for i in range(n+1)])[counts], axis=1)
        order = np.argsort(minimum)
        cdf = np.cumsum(masses[order]) / n**n
        return minimum[order[np.searchsorted(cdf, [alpha/2,1-alpha/2])]].tolist()

    def upper(x, tail):
        # Scaling the grid by the observed range avoids numeric underflow.
        span = np.maximum(1e-14,np.ptp(x,axis=0))
        grid = np.geomspace(.001,100.,100)[:,None] / span
        mgf = logsumexp(grid[:,None,:] * x[None,:,:], axis=1) - np.log(n)
        limit = ((mgf - np.log(tail)/n) / grid).min(axis=0)
        return np.minimum(x.max(axis=0), limit)

    # A low minimum requires any single low margin (union bound). A high
    # minimum requires every margin to be high (take the tightest bound).
    low = -upper(-differences, alpha / (2 * rivals))
    high = upper(differences, alpha / 2)
    return [float(low.min()), float(high.min())]


def contrast(loss, names, candidate, draws=8192, serial=202):
    """Resample whole fields and reselect the opposing model in each bootstrap draw."""
    n = len(loss)
    index = names.index(candidate)
    rivals = np.arange(len(names)) != index
    sampled = np.random.default_rng(42).multinomial(n, np.full(n,1/n), draws)
    means = loss.mean(axis=0)
    bootstrap = sampled @ loss / n
    best = np.flatnonzero(rivals)[means[rivals].argmin()]
    gain = means[best] - means[index]
    delta = bootstrap - bootstrap[:, index, None]
    difference = delta[:, rivals].min(axis=1)
    reference = bootstrap[:,rivals].min(axis=1)
    ordered = np.argsort(means)
    rank = int(np.flatnonzero(ordered == index)[0]) + 1
    omitted = (loss.sum(axis=0)[None,:] - loss) / (n - 1)
    removed_gain = omitted[:,rivals].min(axis=1) - omitted[:,index]
    relative = difference / np.maximum(reference,1e-12)
    return dict(candidate=candidate, rank=rank, best_rival=names[best], gain=gain,
                relative_gain=gain/means[best], interval=np.quantile(difference,[.025,.975]).tolist(),
                interval_99_375=np.quantile(difference,[.003125,.996875]).tolist(),
                **{f'serial_index_{serial}':certified_interval(loss[:,rivals]-loss[:,index,None], .05/(serial*(serial+1)))},
                relative_interval=np.quantile(relative,[.025,.975]).tolist(),
                relative_gain_thresholds={str(x):bool(gain>=x*means[best]) for x in (0,.02,.05)},
                leave_one_out=[float(removed_gain.min()),float(removed_gain.max())],
                brier=dict(zip(names,means)),
                brier_intervals=dict(zip(names,np.quantile(bootstrap,[.025,.975],axis=0).T.tolist())),
                paired_gain={name:dict(gain=float(means[i]-means[index]),
                             interval=np.quantile(delta[:,i],[.025,.975]).tolist())
                             for i,name in enumerate(names) if i!=index})


def analyze(folder, candidate, file='frozen.npz', serial=202):
    with np.load(folder/file) as forecast, np.load(folder/'later.npz') as truth:
        for column in ('key','field'):
            np.testing.assert_array_equal(forecast[column],truth[column])
        field = truth['field']
        lag = truth['lag']
        names = forecast['names'].tolist()
        values = forecast['prob'].astype(float)
    with np.load(folder/'query.npz') as z:
        clocks = z['x'][:,0]
        doses = z['x'][:,8]
    y = lag > 0
    idx = names.index(candidate)
    losses = (values-y[:,None])**2
    def report(include):
        units = np.unique(field[include])
        loss = np.array([losses[include & (field==k)].mean(axis=0) for k in units])
        measured = dict(groups=len(units), decisions=int(include.sum()), events=int(y[include].sum()),
                        unresolved=int((lag[include]<0).sum()))
        if len(units)>1 and measured['events']:
            measured.update(contrast(loss,names,candidate,serial=serial))
        return measured

    # Randomly permuting a forecast in the same recorded field and clock leaves
    # both the sum and the sum of squares invariant. Compute its expected loss.
    means = np.zeros(len(y))
    _, keys = np.unique(np.column_stack([field, clocks]), axis=0, return_inverse=True)
    means[:] = (np.bincount(keys, weights=values[:,idx]) / np.bincount(keys))[keys]
    penalty = 2*y*(values[:,idx]-means)
    fields = np.unique(field)
    within = np.array([penalty[field==k].mean() for k in fields])
    draws = np.random.default_rng(42).multinomial(len(fields),np.full(len(fields),1/len(fields)),8192)
    return dict(primary=report(np.ones(len(y),dtype=bool)), known_followup=report(lag>=0),
                by_dose={str(d):report(doses==d) for d in np.unique(doses)},
                pooled_auc={name:float(roc_auc_score(y,values[:,j])) for j,name in enumerate(names)},
                loss_by_field={str(k):dict(decisions=int((field==k).sum()),events=int(y[field==k].sum()),
                              brier=dict(zip(names,losses[field==k].mean(axis=0)))) for k in fields},
                within_field_time_permutation=dict(gain=float(within.mean()),
                    interval=np.quantile(draws @ within / len(fields),[.025,.975]).tolist()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    args = cli.parse_args()
    root = args.root
    seal = json.loads((root/'freeze.json').read_text())
    for name, digest in seal['files'].items():
        if sha(root/name) != digest:
            raise ValueError(f'Sealed bank mismatch at {name}')
    results = {}
    for site in ('Clemson20','Granada','Clemson10'):
        serial = seal.get('serial', 202)
        results[site] = analyze(root/site, seal['candidate'],serial=serial)
        small = analyze(root/site,seal['candidate'],'frozen_small.npz',serial=serial)
        results[site]['common_1536'] = small['primary']
        results[site]['common_1536_auc'] = small['pooled_auc']
        p = results[site]['primary']
        print(site, p['groups'],p['decisions'],p['events'],p['unresolved'],p['rank'],p['brier'][seal['candidate']],
              p['best_rival'], p['brier'][p['best_rival']],p['gain'],p['interval'],flush=True)
    (root/'scores.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
