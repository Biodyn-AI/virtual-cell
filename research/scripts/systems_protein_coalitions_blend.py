"""Post hoc upper bound for adding 1031 to one older method or the site leader.

This uses only completed score arrays. The formula requires squared loss and
unprojected arithmetic mixtures. It never issues a prediction.
"""
import gzip
import json
from pathlib import Path
import sys

import numpy as np


def partners(panel, spec, nominee, leader):
    """Recover every distance from the already scored half-weight mixtures."""
    i, j, alpha = spec.T
    halves = np.flatnonzero((j == nominee) & (alpha == .5))
    np.testing.assert_array_equal(i[halves], np.arange(nominee))
    old = panel[:,:nominee]
    new = panel[:,nominee,None]
    distance = 2*(old+new) - 4*panel[:,halves]
    for w in (.25, .75):
        indices = np.flatnonzero((j == nominee) & (alpha == w))
        expected = w*old + (1-w)*new - w*(1-w)*distance
        np.testing.assert_allclose(panel[:,indices], expected, atol=1e-14, rtol=0.)

    # D(new, old) - loss(old) is affine in the old predictions. This
    # recovers D to the leader even when the leader is a two-method blend.
    a,b,w = spec[leader]
    if not (0 <= a <= b < nominee):
        raise ValueError('Leader outside prior field')
    linear = distance-old
    extra = w*linear[:,int(a)] + (1-w)*linear[:,int(b)] + panel[:,leader]
    return np.column_stack((old, panel[:,leader])), np.column_stack((distance, extra))


def optimum(new, old, distance):
    """Minimize loss of w*new + (1-w)*old over 0 <= w <= 1."""
    if not np.isfinite(distance).all() or distance.min() < -1e-14:
        raise ValueError('Invalid squared distance')
    distance = np.maximum(0., distance)
    slope = old-new+distance
    w = np.divide(slope, 2*distance, out=(old>new).astype(float), where=distance>0)
    w = np.clip(w, 0., 1.)
    return w, (1-w)*old + w*new - w*(1-w)*distance


def evaluate(panel, spec, nominee, leader, previous, draw_plan, sampled, site_id, summary):
    n = len(panel)
    old, distance = partners(panel, spec, nominee, leader)
    new = panel[:,nominee,None]
    best, omitted, _, draws = draw_plan.rivals(panel[:,previous], site_id, sampled, draw_plan.DRAWS)
    np.testing.assert_allclose(best, summary['rival'], atol=1e-14, rtol=0.)

    def adaptive(prob):
        _, losses = optimum(prob @ new, prob @ old, prob @ distance)
        # Re-optimize even after seeing each resample. This cannot be worse
        # than a fixed partner and coefficient in the same family.
        return np.column_stack((losses[:,-1], losses[:,:-1].min(1)))

    w, losses = optimum(new.mean(0), old.mean(0), distance.mean(0))
    indices = [-1, int(losses[:-1].argmin())]
    leave = adaptive((1 - np.eye(n))/(n-1))
    records = []
    for j,k in enumerate(indices):
        records.append(dict(index=int(leader if k==-1 else k), weight=float(w[k]),
                            loss=float(losses[k]), gain_pct=float(100*(1-losses[k]/best)),
                            min_omit_pct=float((100*(1-leave[:,j]/omitted)).min()), schedules={}))
    for size, rivals in draws.items():
        plan = draw_plan.counts(n,site_id,size)
        np.testing.assert_allclose(draw_plan.intervals(rivals - (plan @ new[:,0])/n)['97.5'],
                                   summary['absolute'][str(size)]['97.5'], atol=1e-14, rtol=0.)
        answer = np.vstack([adaptive(chunk/n) for chunk in np.array_split(plan, size//1024)])
        for k,r in enumerate(records):
            absolute = rivals-answer[:,k]
            r['schedules'][size] = dict(absolute=draw_plan.intervals(absolute),
                                        percent=draw_plan.intervals(100*absolute/rivals))
    return dict(leader=records[0], singles=records[1])


def main(root, pin, dest):
    from scripts import systems_protein_coalitions_score as score
    from scripts.five_expected_rank_run import checked, load_module, FAST, SITES, write
    path = checked(root/'scores/summary.json.gz', pin)
    doc = json.loads(gzip.decompress(path.read_bytes()))
    assert doc['study']==1031 and doc['previous']==score.PREVIOUS
    labels, spec, fields = score.fields(doc['methods'])
    sampled = load_module(score.source.old.ROOT/'fast.py', FAST).sampled
    prior = fields['previous']
    reports = {}
    for site_id, site in enumerate(SITES):
        file = site+'.npy'
        panel = np.load(checked(root/'scores'/file, doc['files'][file]))
        summary = doc['sites'][site]['previous']
        leader = prior[panel[:,prior].mean(0).argmin()]
        assert labels[leader]==summary['winner']
        report = evaluate(panel, spec, score.INDEX, leader, prior, score.ceiling,
                          sampled, site_id, summary)
        for record in report.values():
            record['partner'] = labels[record['index']]
        print(site, {k:v['gain_pct'] for k,v in report.items()}, flush=True)
        reports[site] = report
    print(write(dest, dict(study=1031, score=pin, post_hoc=True, sites=reports)))


if __name__=='__main__':
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
