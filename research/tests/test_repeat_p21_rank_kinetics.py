import numpy as np

from repeat_p21_rank_kinetics import fit_weight, evaluate_field


def test_weight_uses_equal_lab_mass_and_stays_neutral_on_a_tie():
    y = np.array([0.] * 30 + [1.])
    sites = np.array([0] * 30 + [1])
    low, high = np.zeros((31, 9)), np.ones((31, 9))
    assert fit_weight(low, high, y, sites) == .5
    assert fit_weight(low, high, y, sites, selected=0) == 1.
    assert fit_weight(low, high, y, sites, selected=1) == 0.
    assert fit_weight(high, high, y, sites) == .5


def test_reselected_best_includes_both_original_and_new_controls():
    y = np.zeros(2)
    cube = np.broadcast_to(np.array([[.2,0.,.4,.15],[.2,.4,0.,.15]])[:,:,None], (2,4,9))
    answer = evaluate_field(cube,y,['candidate','left','right','without_kinetics'],3,512)
    assert answer['historical_field']['strongest'] in ('left','right')
    assert answer['all']['strongest']=='without_kinetics'
    assert answer['all']['cell_95'][0]<-.09
    assert answer['all']['rank']==2
