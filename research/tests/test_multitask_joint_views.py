import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from multitask_joint_views import selections, aggregate, combine_new


def test_primary_has_no_tissue_and_separate_views():
    names=['protein/median','protein/ridge','drug/median','drug/logit','both/joint_shared','drug/joint_shared','protein/joint_shared','both/ridge_tissue_a4','both/tissue_median']
    sets=selections(names, 'protein')
    assert all('tissue' not in n for n in sets['adaptive_views'])
    assert 'drug/median' not in sets['adaptive_views']
    assert sets['joint_views']==['both/joint_shared','drug/joint_shared','protein/joint_shared']
    assert 'both/ridge_tissue_a4' in sets['tissue_adaptive_views']
    assert sets['drug/specialist']==['drug/median','drug/logit','drug/joint_shared']


def test_saved_weights_control_new_predictions():
    bank={'x':np.ones((2,2)),'y':np.full((2,2),3.)}
    np.testing.assert_array_equal(combine_new(bank,{'x':.75,'y':.25}),np.full((2,2),1.5))
    np.testing.assert_array_equal(aggregate({'protein/ridge':.3,'both/ridge':.7}),[.3,0,.7])
