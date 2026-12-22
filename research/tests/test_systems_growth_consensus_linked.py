"""Study 974 linked-component amendment. Whole connected components stay intact."""
import numpy as np
from test_systems_growth_consensus import example
from test_systems_growth_edges import labels
from scripts import systems_growth_consensus as primary
from scripts import systems_growth_consensus_linked as linked
from scripts import systems_growth_consensus_linked_score as scoring


def test_transitivity_across_sites_and_deterministic_ties():
    x = example()
    x.loc[60:63,'plate'] = 1
    assignment = np.full(len(x),-1)
    for k,(fit,test) in enumerate(linked.components(x)):
        assert len(fit)+len(test)==len(x)
        assert not set(fit)&set(test)
        assert (assignment[test]==-1).all()
        assignment[test] = k
    assert (assignment>=0).all()
    np.testing.assert_array_equal(assignment[:60],assignment[60:])
    np.testing.assert_array_equal(assignment[:10],[0,0,0,0,1,1,2,2,3,3])
    assert np.ptp(np.bincount(assignment))<=4


def test_expanded_nested_groups_include_every_previous_prediction():
    base = labels()+primary.NAMES
    earlier,entries,groups = linked.prior.field(base)
    names,ix,roster = scoring.field(base+linked.NAMES)
    assert len(names)==70822 and names[:len(earlier)]==earlier
    assert names[-1]=='consensus974L' and not (ix[:-1]==699).any()
    np.testing.assert_array_equal(ix[:len(earlier)],entries)
    for k,g in groups.items():
        np.testing.assert_array_equal(roster['974_'+k],g)
    assert [len(roster[k]) for k in ('all','singles','controls','matched','new_matched')]==[70821,375,36,561,28]
