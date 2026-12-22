import numpy as np
import pytest
from scripts import protein1048_verify as review
from scripts import protein1048_score as score


def test_independent_comparisons_and_misreported_schedules():
    rng = np.random.default_rng(952)
    labels = ['coalitions1031','orderflow991','shared1037','conditional1041',
              'conditional1041/direct_joint','transport1044','transport1044/direct','constant']
    columns = review.raw.names(score.issue.NAMES,True)
    base = rng.uniform(.53,.67,(4,len(labels)))
    novel = rng.uniform(.5,.8,(4,len(columns)))
    extra = rng.uniform(.5,.8,(4,2))
    sizes = [19,87]
    stress = dict(best=.37,omitted=np.full(4,.4),draws={k:np.full(k,.38) for k in sizes},winner='stress')
    rows = score.evaluate(base,labels,[7],novel,extra,columns,0,stress,
                          lambda m,w:(w@m[:,:-1]/4).min(1),sizes)
    def rescan(matrix,weights):
        return (weights@(matrix[:,:-1]-matrix[:,[-1]])).min(1)
    args = (0,base,labels,novel,extra,columns,stress,rows,rescan,sizes)
    review.verify_site(*args)
    assert len(rows)==37 and rows['full']['rivals']==len(labels)+117
    rows['direct_vs_unadapted']['intervals'][87]['99.375'][0] -= .1
    with pytest.raises(AssertionError):
        review.verify_site(*args)
