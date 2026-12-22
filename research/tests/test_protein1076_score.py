from scripts import protein1076_score as score
import numpy as np


def test_reselection_across_control_and_previous_fields():
    summary = (np.array([.5,.4]),'prior',np.array([.3,.5]),{11:np.array([.4,.4])})
    controls = (np.array([.42,.51]),'control',np.array([.5,.34]),{11:np.array([.48,.2])})
    points,winner,omit,draws = score.union(summary,controls)
    assert winner=='prior' and len(points)==4
    np.testing.assert_array_equal(omit,[.3,.34])
    np.testing.assert_array_equal(draws[11],[.4,.2])


def test_strong_overall_requires_both_labs_no_adverse_and_both_schedules():
    def contrast(x):
        return dict(gain=x,omissions=[.1,.1],absolute={n:{'97.5':[x,x]} for n in score.DRAWS})
    sites = {s:{k:contrast(1. if i<2 else 0.) for k in score.GATE} for i,s in enumerate(score.prior.SITES)}
    assert score.decision(sites)['attribution']['qualifies']
    sites['Berlin']['direct_vs_old']['absolute'][65536]['97.5'][0]=-.1
    assert score.decision(sites)['qualifies'] and not score.decision(sites)['attribution']['qualifies']
    sites['Miami']['full'] = contrast(-1.)
    assert not score.decision(sites)['qualifies']
