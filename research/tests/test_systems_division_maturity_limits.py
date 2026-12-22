import numpy as np
from scripts import systems_division_maturity_limits as v


def test_repeated_failure_mass_is_counted_jointly_even_if_neither_row_is_mandatory():
    # A common mixture cannot hit both zero-error targets.
    errors = np.array([[0.,1.],[1.,0.]])
    fields = np.arange(2)
    group = np.zeros(2,dtype=int)
    # Two distinct equiprobable patterns impose each constraint. Exempting one is insufficient.
    scenarios = np.vstack([np.eye(2),np.eye(2)])
    baseline = np.full(4,.01)
    report = v.search(errors,fields,group,scenarios,baseline,np.full(4,90),146)
    assert report['status']=='excluded'
    assert len(report['nodes'])==3
    assert report['minimum_certificate']>0.
    # A different prediction in each group can match both targets.
    direct = v.search(errors,fields,fields,scenarios,baseline,np.full(4,90),146)
    assert direct['status']=='feasible'


def test_required_scenarios_cannot_be_exempted():
    errors = np.array([[0.,1.],[1.,0.]])
    report = v.search(errors,np.arange(2),np.zeros(2,dtype=int),np.eye(2),
                      np.array([.01,.01]),np.array([147,147]),146)
    assert report['status']=='excluded'
    assert len(report['nodes'])==1


def test_bootstrap_budget_is_conservative_at_linear_interpolation_boundary():
    _,mass = v.sampling.draws(6)
    assert v.budget(mass)==146
    assert 145 < (6**6-1)*.003125 < 146
