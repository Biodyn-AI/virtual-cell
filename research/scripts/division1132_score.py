"""Reproduce the full earlier division field and score forward calibration."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scripts import division1077_transfer_score as prior
from scripts import division1132 as model

SCORES = 'f8045cbb372a748644d35400193e163d1bba3120c5f927e3484533204ed7ae03'


def minimum(w, floor, extra):
    return np.minimum(floor, (w@extra).min(1))


def decompose(field, y, p):
    _, code, size = np.unique(field, return_inverse=True, return_counts=True)
    loss = (p-y)**2 / (len(size)*size[code])
    return dict(split=loss[y == 1].sum(), other=loss[y == 0].sum())


def archive(path, pin, name):
    record = json.loads(prior.b.checked(path/'scores.json', pin).read_bytes())
    return prior.b.load(prior.b.checked(path/name, record['files'][name])), record


def evaluate(site, view, packet, lag):
    name = site+'_'+view+'.npz'
    older, _ = archive(prior.s.PREV, prior.s.SCORES, name)
    state, _ = archive(prior.s.OUT, prior.v.SCORES, name)
    marker, summary = archive(prior.OUT, SCORES, name)
    ref = summary['panels'][site][view]
    mask = lag >= 0 if view == 'resolved' else np.ones(len(lag), bool)
    y = (lag[mask] > 0).astype(float)
    f, h = packet['field'][mask], packet['x'][mask, 0]
    p, labels = packet['pred'][mask], packet['names'].tolist()
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    units = np.unique(f)
    for check in [older['units'], state['recordings'], marker['recordings']]:
        np.testing.assert_array_equal(units, check)
    n = len(units)
    draws, mass = prior.v.schedule(n)
    w = np.vstack([np.ones(n)/n, (1.-np.eye(n))/(n-1), draws])
    # The 1068 minima were indexed by this same ordered resampling schedule.
    history = np.column_stack([older['extras'], older['candidate'], state['controls'],
                               state['trial'], marker['controls'], marker['trial']])
    hist = minimum(w, older['base_minima'], history)
    assert history.shape[1]+len(older['base_points']) == 150779
    control = ref['groups']['full']
    assert np.isclose(hist[0], min(control['brier'], ref['nominee']), atol=1e-13, rtol=0.)
    # Recover and verify the preceding intervals with the same distribution.
    prev = minimum(w, older['base_minima'], history[:, :-1])
    assert prior.v.verify_row(control, prev, w@marker['trial'], n, mass) < 1.e-8
    others, trial, chance = prior.s.score.losses(f, h, y, p[:, :-1], [p[:, -1]])
    np.testing.assert_allclose(np.column_stack([others[:, :len(labels)-1], trial]),
                               model.losses(f, y, p), atol=1.e-13)
    names = labels[:-1]+['+'.join(pair) for pair in combinations(labels[:-1], 2)]
    best = names[others.mean(0).argmin()]
    leader = control['winner'] if control['brier'] <= ref['nominee'] else 'marker1077'
    own = w@trial
    full = minimum(w, hist, others)
    def paired(label, rival, candidate=own):
        row = prior.s.contrast(label, rival[0], candidate[0], rival[n+1:], candidate[n+1:],
                               mass, (rival-candidate)[1:n+1])
        assert prior.v.verify_row(row, rival, candidate, n, mass) < 1.e-8
        return row
    generic = older['base_singles']
    comp = dict(full=paired(leader if hist[0] <= others.mean(0).min() else best, full),
                history=paired(leader, hist), marker=paired('marker1077', w@marker['trial']),
                start=paired('marker1077_start', w@marker['controls'][:, 7]),
                public=paired('best_public', (w@generic[:, 24:26]).min(1)),
                assignment=paired('random', w@chance))
    # Check label positions from the actual authority, not column order by convention.
    for method in ('local_phase', 'age', 'tabicl', 'tabdpt'):
        j = older['comparisons'].tolist().index(method)
        comp[method] = paired(method, w@generic[:, j])
    for j, k in enumerate(labels[:-1]):
        comp[k] = paired(k, w@others[:, j])
    screen = {k: paired(leader, hist, w@others[:, j]) for j, k in enumerate(names)}
    parts = {k: decompose(f, y, a) for k, a in zip(labels, p.T, strict=True)}
    print(site, view, own[0], comp['full']['pct'], best, flush=True)
    return dict(n=len(f), events=int(y.sum()), recordings=n, brier=own[0],
                comparisons=comp, best_control=best, history_screen=screen, parts=parts)


def main(root):
    panels = {}
    for site in model.SITES:
        packet = prior.b.load(root/f'{site}.npz')
        lag = prior.s.outcomes(site, packet)
        item = {view: evaluate(site, view, packet, lag) for view in ('all', 'resolved')}
        item['weights'] = dict(zip(packet['names'].tolist(), packet['weight']))
        panels[site] = item
    comp = [panels[s]['all']['comparisons'] for s in ('Clemson20', 'Granada')]
    keep = all(min(c['full']['absolute']['99375'][0], c['full']['omission'][0],
                   c['assignment']['absolute']['975'][0]) > 0 for c in comp)
    return dict(panels=panels, passed=bool(keep))


if __name__ == '__main__':
    report = main(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
