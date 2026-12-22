import numpy as np
from scripts import division1077_score as score


def test_reselection_retains_old_minima_prior_nominee_and_new_pairs():
    original = np.full((3,548),5.)
    extra = np.full((3,259),6.)
    extra[1,258] = 2.
    original[:,25] = 4.
    new = np.full((3,55),8.)
    new[2,10] = .25
    samples = score.reduce(np.eye(3),np.array([3.,3.,3.]),original,extra,
                           np.array([4.,4.,.5]),new,np.ones(3))
    np.testing.assert_array_equal(samples['full'],[3.,2.,.25])
    np.testing.assert_array_equal(samples['history1068'],[3.,2.,.5])
    np.testing.assert_array_equal(samples['public'],[4.,4.,4.])
    np.testing.assert_array_equal(samples['singles'],[4.,4.,.5])
    np.testing.assert_array_equal(samples['refits'],[8.,8.,.25])


def test_plan_requires_both_laboratories_and_every_omission():
    def row():
        return dict(absolute={'99375':[.001,.02],'975':[.01,.02]},omission=[.01,.03])
    panels = {site:{'all':{'comparisons':{k:row() for k in ['full','assignment','refits',*score.m.NAMES[:-1]]}}}
              for site in ('Clemson20','Granada')}
    assert score.decisions(panels)==(True,True)
    panels['Granada']['all']['comparisons']['refits']['absolute']['975'][0] = 0.
    assert score.decisions(panels)==(True,False)
    panels['Clemson20']['all']['comparisons']['full']['omission'][0] = 0.
    assert score.decisions(panels)==(False,False)
