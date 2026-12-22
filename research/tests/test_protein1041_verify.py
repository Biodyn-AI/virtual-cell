import numpy as np
import pytest
from scripts import protein1041_verify as check


def test_replay_preserves_all_limits_and_detects_a_corrupt_tail():
    rng = np.random.default_rng(952)
    labels = ['coalitions1031','orderflow991','shared1037','constant']
    columns = check.review.names(check.score.issue.NAMES,True)
    base = rng.uniform(.53,.67,(4,len(labels)))
    novel = rng.uniform(.5,.8,(4,len(columns)))
    sizes = [19,87]
    stress = dict(best=.37,omitted=np.full(4,.4),draws={k:np.full(k,.38) for k in sizes},winner='stress')
    rows = check.score.evaluate(base,labels,[3],novel,columns,0,stress,
                                 lambda m,w:(w@m[:,:-1]/4).min(1),sizes)
    def rescan(matrix,weights):
        return (weights@(matrix[:,:-1]-matrix[:,[-1]])).min(1)
    args = (0,base,labels,novel,columns,stress,rows,rescan,sizes)
    check.verify_site(*args)
    rows['direct_vs_separate']['intervals'][87]['99.375'][0] -= .1
    with pytest.raises(AssertionError):
        check.verify_site(*args)


def test_paired_verdict_requires_each_control():
    def record():
        return dict(gain=1.,omissions=[.2,.1],absolute={'16384':{'97.5':[.2,.6]},'65536':{'97.5':[.3,.7]}})
    rows = {site:{k:record() for k in check.score.ATTRIBUTION} for site in check.prior.SITES}
    assert check.verdict(rows)['attribution']['qualifies']
    rows['Stanford']['direct_vs_separate']['absolute']['16384']['97.5']=[-.6,-.3]
    assert check.verdict(rows)['qualifies'] and not check.verdict(rows)['attribution']['qualifies']
    rows['Berlin']['full']['omissions'][1]=-.2
    assert ['Stanford','Berlin'] not in check.verdict(rows)['pairs']
