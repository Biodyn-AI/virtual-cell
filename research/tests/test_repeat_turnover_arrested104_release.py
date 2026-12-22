import numpy as np
import pytest

from repeat_turnover_arrested104_release import insert, matched_ablation


def test_native_offsets_and_fallback_are_restored_on_the_original_physical_axis():
    issued=insert(np.array([[.4,.6],[.1,-.8]]),np.array([2,0]),np.array([.5,.4]),np.array([.3,.4,.7]))
    np.testing.assert_allclose(issued,[[.5,0.],[.4,.4],[.9,1.]])
    with pytest.raises(ValueError):
        insert(np.ones((2,2)),np.array([0,0]),np.ones(2),np.ones(3))


def test_matched_ablation_uses_the_named_comparator_and_all_physical_draws():
    names=['other','arrested_rate_matched_ablation','arrested_rate_stack']
    native={'observed':3,'nominee_mae':.25,'all_mae':dict(zip(names,[.4,.375,.25])),
            'uncertainty':{'gene':{'paired_ci95':[[.1,.2],[-.125,.25],[0.,0.]]}}}
    pairs=matched_ablation(native,names,[.125,0.,-.25])
    assert pairs['gain']==.125 and pairs['paired_ci95']['gene']==[-.125,.25]
    assert pairs['three_culture_resamples']=={'wins':1,'total':3,'gains':[.125,0.,-.25]}
    assert matched_ablation({'observed':0},names,[])=={'observed':0}
