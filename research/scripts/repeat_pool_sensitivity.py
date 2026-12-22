"""Enumerate every resampling of the two or nine entire processing groups in family 210."""
import argparse
import gzip
import hashlib
from itertools import combinations
import json
from math import factorial
from pathlib import Path

import numpy as np


def distribution(n):
    """Count all ordered draws using the much smaller set of occupancy vectors."""
    if not 2 <= n <= 9:
        raise ValueError('Exact enumeration supports two through nine groups')
    separators = np.asarray(list(combinations(range(1, 2*n), n-1)))
    counts = np.diff(separators, axis=1, prepend=0, append=2*n) - 1
    facts = np.array([factorial(k) for k in range(n+1)])
    multiplicity = facts[n] // facts[counts].prod(1)
    assert multiplicity.sum() == n**n
    return counts, multiplicity


def intervals(values, multiplicity):
    order = values.argsort()
    cumulative = multiplicity[order].cumsum()
    limits = {}
    for key, tail in [('95',8), ('97_5',4), ('99_375',1)]:
        # Generalized inverse of the empirical CDF at the requested tail probabilities.
        pos = np.searchsorted(cumulative*320, cumulative[-1]*np.array([tail,320-tail]))
        limits['interval'+key] = values[order[pos]].tolist()
    return limits


def summarize(scores, pools, *, equal=False):
    """Reselect the strongest eligible rival for each draw and each group omission."""
    names, group, sizes = np.unique(pools, return_inverse=True, return_counts=True)
    if (len(scores) != len(pools) or scores.ndim != 2 or scores.shape[1] < 2
            or not np.isfinite(scores).all() or scores.min() <= 0):
        raise ValueError('Expected positive errors and one processing label per donor')
    counts, freq = distribution(len(names))
    total = np.zeros((len(names), scores.shape[1]))
    np.add.at(total, group, scores)
    if equal:
        total /= sizes[:, None]
        sizes = np.ones_like(sizes)
    mean = total.sum(0)/sizes.sum()
    omitted = (total.sum(0) - total) / (sizes.sum()-sizes)[:, None]
    weights = counts/(counts @ sizes)[:, None]
    best = np.full(len(weights), np.inf)
    for start in range(0, scores.shape[1]-1, 256):
        block = total[:, :-1][:, start:start+256]
        best = np.minimum(best, (weights @ block).min(1))
    gain = best - weights @ total[:, -1]
    return dict(groups=names.tolist(), equal_group_weight=equal,
                ordered_draws=int(freq.sum()), distinct_count_vectors=len(freq),
                gain=float(mean[:-1].min()-mean[-1]),
                percent=float(100*(mean[:-1].min()-mean[-1])/mean[:-1].min()),
                mass_at_or_below_zero=float(freq[gain<=0].sum()/freq.sum()),
                leave_one_group_gain=(omitted[:, :-1].min(1)-omitted[:, -1]).tolist(),
                **intervals(gain, freq), percent_uncertainty=intervals(100*gain/best, freq))


def audit(primary, extension):
    report = {}
    for site, n in [('Xvir',9), ('NIH',2)]:
        study, extra = primary['sites'][site], extension['sites'][site]
        scores = np.asarray(study['scores'])
        public = set(study['methods'][:38]) | {'cytovi'}
        selected = [j for j,k in enumerate(study['methods']) if set(k.split('+')) <= public]
        if (len(set(study['pools'])) != n or len(selected) != 780
                or study['methods'][-1] != 'consensus' or study['donors'] != extra['donors']):
            raise ValueError('Unexpected processing groups, donors or methods')
        expanded = np.c_[scores[:,:-1], extra['additional_scores'], scores[:,-1]]
        report[site] = {}
        for label, bank, benchmark in [('primary',scores,study['primary']),
                                       ('expanded',expanded,extra['expanded']),
                                       ('conventional',scores[:, selected+[-1]],study['conventional'])]:
            check = {name:summarize(bank,study['pools'],equal=(name=='equal'))
                     for name in ('donor','equal')}
            np.testing.assert_allclose(check['donor']['gain'], benchmark['gain'], rtol=0, atol=1e-12)
            if label == 'primary':
                np.testing.assert_allclose(check['equal']['leave_one_group_gain'],
                                           study['technical_groups']['leave_one_gain'], rtol=0, atol=1e-12)
            report[site][label] = check
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    args = cli.parse_args()
    base = (args.folder/'repeat_panel_scores.json.gz').read_bytes()
    added = (args.folder/'repeat_panel_pair_stress.json.gz').read_bytes()
    primary, extension = (json.loads(gzip.decompress(blob)) for blob in (base,added))
    if extension['primary_sha256'] != hashlib.sha256(base).hexdigest():
        raise ValueError('Incompatible donor score archives')
    output = dict(primary_sha256=extension['primary_sha256'],
                  extension_sha256=hashlib.sha256(added).hexdigest(), sites=audit(primary,extension))
    path = args.folder/'repeat_pool_sensitivity.json'
    encoded = json.dumps(output,indent=2,allow_nan=False)+'\n'
    if path.exists():
        assert path.read_text() == encoded
    else:
        path.write_text(encoded)
