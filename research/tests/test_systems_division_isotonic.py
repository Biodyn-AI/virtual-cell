import numpy as np
from scripts import systems_division_isotonic as m


def test_ties_and_reversed_labels_merge_to_recording_balanced_mean():
    ranks = np.array([0,0,1,1])
    y = np.array([1.,0.,0.,0.])
    records = np.array([0,1,1,1])
    exact = m.solution(y,ranks,records,np.array([.4,.6]))
    np.testing.assert_allclose(exact,[.4,.4])


def test_common_optimum_proven_with_conflicting_laboratories():
    # The two locations have opposite deterministic labels for an identical score.
    y = np.array([0.,1.])
    rank = np.array([0,0])
    records = np.arange(2)
    for benchmark in (.22,.28):
        answer,dual,curve = m.solve(y,rank,records,np.eye(2),np.full(2,benchmark))
        assert abs(answer['lower']-(.25-benchmark))<1.e-9
        assert abs(answer['upper']-(.25-benchmark))<1.e-9
        np.testing.assert_allclose(dual,[.5,.5])
        np.testing.assert_allclose(curve,[.5])


def test_tangent_bound_survives_a_poor_solution():
    y = np.array([1.,0.,1.,0.])
    ranks = np.arange(4)
    for curve in (np.linspace(0,1,4),np.zeros(4),np.repeat(.5,4)):
        lower = m.tangent(y,ranks,np.ones(4)/4,curve)
        assert lower<=.25+1.e-13
    assert abs(lower-.25)<1.e-12


def test_mandatory_multiplicities_and_one_omission():
    scenarios = m.mandatory()
    assert scenarios.shape[1]==6
    np.testing.assert_allclose(scenarios.sum(1),1)
    assert any(np.allclose(row,[0,.2,.2,.2,.2,.2]) for row in scenarios)
    assert any(np.allclose(row,np.array([2,0,1,2,0,1])/6) for row in scenarios)
    assert not any(row[0]==1 for row in scenarios)
