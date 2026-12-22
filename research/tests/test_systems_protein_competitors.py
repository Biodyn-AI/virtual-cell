import numpy as np
from scripts import systems_protein_competitors as c


def test_common_cannot_pick_different_rival_by_lab():
    # The first and last rivals each win a site, but lose elsewhere.
    lead = np.array([[3.,1.,-2.],[-2.,2.,3.]])
    choice = c.best(lead,['A','both','B'])
    assert choice=={'name':'both','sites':[1.,2.],'lead':1.,'count':1}


def test_ties_and_tolerance():
    tied = c.best(np.array([[0.,3.e-10],[2.,1.]]),['a','b'])
    assert tied['count']==0
    assert tied['lead']==3.e-10


def test_blocked_search_matches_draw_by_draw():
    rng = np.random.default_rng(16)
    panels = [rng.uniform(.04,.07,(n,9)) for n in (3,4,5,6,7,9)]
    views = {'previous':np.array([2,4,6]),'eligible':np.array([1,2,4,6,7])}
    draws = [rng.integers(len(p),size=(23,len(p))) for p in panels]
    counts = [c.design(d) for d in draws]
    individual = {'public':np.array([0,5]),'full':np.arange(8)}
    common,rivals = c.resample(panels,counts,8,views,individual,block=4)
    for i in range(23):
        means = np.stack([p[d[i]].mean(0) for p,d in zip(panels,draws,strict=True)])
        for k,methods in individual.items():
            np.testing.assert_allclose(rivals[k][i],means[:,methods].min(1))
        for k,methods in views.items():
            for j,group in enumerate(c.GROUPS):
                expected = max(min(100*(means[g,8]-means[g,m])/means[g,8]
                                   for g in group) for m in methods)
                np.testing.assert_allclose(common[k][i,j],expected,atol=1.e-12)


def test_one_omission_at_one_site():
    values = np.array([[1.,2.],[1.,2.],[1.,.1]])
    means = c.omit(values)
    np.testing.assert_allclose(means,[[1.,1.05],[1.,1.05],[1.,2.]])
    assert c.best(c.leads(means,0)[:,[1]],['a'])['count']==0

def test_older_omissions_are_percentages():
    panel = np.array([[1.,2.],[3.,5.],[1.,2.]])
    study = {'sites':{site:{'test':dict(winner='other',gain=4/3,percent=400/9,
                                            omissions=[300/7,50.,300/7])} for site in c.prior.SITES}}
    indices = [np.eye(3)]
    estimates = {'test':np.tile(panel[:,1,None],(1,6))}
    scored = c.comparisons([panel]*6,['nominee','other'],0,indices*6,estimates,
                           {'test':np.array([1])},study)
    np.testing.assert_allclose(scored['Stanford']['test']['gain'],[4/3,400/9])
