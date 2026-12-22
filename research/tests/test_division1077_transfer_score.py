import numpy as np
from scripts import division1077_transfer_score as s


def test_reselection_restores_prior_and_both_nominees():
    w = np.eye(4)
    floor = np.array([3.,3.,3.,3.])
    old = np.full((4,260),4.)
    old[0,-1] = 2.
    previous = np.full((4,56),6.)
    previous[1,-1] = 2.5
    current = np.full((4,36),7.)
    current[2,-1] = 1.
    prior,expanded = s.select(w,floor,old,previous,current)
    np.testing.assert_array_equal(prior,[2.,2.5,3.,3.])
    np.testing.assert_array_equal(expanded,[2.,2.5,1.,3.])


def test_claim_needs_correct_coverage_and_both_primary_sites():
    def view():
        return dict(all=dict(groups=dict(full=dict(absolute={'99375':[.01,.1]},omission=[.01,.1]),
                                         assignment=dict(absolute={'975':[.01,.1]}))))
    panels = {k:view() for k in ('Clemson20','Granada','Clemson10')}
    assert s.claim(panels)
    panels['Clemson10']['all']['groups']['full']['omission'][0] = -.01
    assert s.claim(panels)
    panels['Granada']['all']['groups']['assignment']['absolute']['975'][0] = 0.
    assert not s.claim(panels)
