"""999. Hindsight selection at successively finer groupings."""
import numpy as np

from scripts import systems_citrate_kriging_choice as m


def test_finer_selection_respects_person_and_target_denominators():
    d = np.array([3,5,3])
    mask = np.array([[True,False],[True,True],[True,True]])
    losses = np.array([[[0.,.6],[0.,0.]],[[.8,.1],[.1,.8]],[[.5,.2],[.7,.1]]])
    limits,counts = m.select(d,losses,mask)
    np.testing.assert_allclose(limits['person'],[.3,.45])
    np.testing.assert_allclose(limits['tumor'],[.075,.45])
    np.testing.assert_allclose(limits['compound'],[.075,.1])
    assert counts==dict(person=[2,0],tumor=[2,1],compound=[2,3])


def test_citrate_has_only_two_levels_and_ties_use_first_label():
    d = np.array([1,1,1,3])
    losses = np.array([[.2,.1],[.2,.1],[.2,.3],[.1,.1]])
    limits,counts = m.select(d,losses[:,None],np.ones((4,1),bool))
    np.testing.assert_allclose(limits['person'],[.5/3,.1])
    np.testing.assert_allclose(limits['tumor'],[.4/3,.1])
    assert counts==dict(person=[1,1],tumor=[2,2])
