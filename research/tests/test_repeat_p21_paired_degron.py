import numpy as np
from repeat_p21_paired_degron import continue_from_issue


def test_ablating_only_future_s_phase_loss_leaves_other_states_identical():
    p53=np.tile(110.+40*np.cos(np.arange(22)),(2,1));start=np.array([40.,150.]);base=(70.,130.,.2,0.,'basal');g1s=(70.,130.,.2,9.,'g1_s')
    np.testing.assert_array_equal(continue_from_issue(p53,start,base,1),continue_from_issue(p53,start,base,50))
    assert np.all(continue_from_issue(p53,start,g1s,1)>continue_from_issue(p53,start,g1s,50))


def test_genotype_interaction_resamples_separate_cell_populations():
    from repeat_p21_paired_radiation_score import genotype_contrast
    outcome=genotype_contrast(np.full(4,2.),np.full(7,-1.))
    assert outcome['wild_type_minus_mutant']==3.
    assert outcome['conditional_95']==[3.,3.]
