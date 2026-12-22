import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_fewshot_v3 import calibration_blocks, shrink_offset, tune_offset


def test_four_donor_blocks_are_disjoint_and_ignore_order():
    ids=np.array(['person'+str(i) for i in range(12)])
    r=calibration_blocks(ids);s=calibration_blocks(ids[::-1]);assert r.shape==(3,4)
    np.testing.assert_array_equal(ids[r],ids[::-1][s]);assert len(set(ids[r].ravel()))==12


def test_offset_recovers_constant_assay_change_and_handles_missing_entries():
    rng=np.random.default_rng(42);genes=np.array(['g'+str(i) for i in range(120)]);ref=rng.normal(size=(len(genes),4))
    x=np.tile(-.12,(4,len(genes)));x[2,:10]=np.nan
    np.testing.assert_allclose(shrink_offset(x,ref,genes),-.12,atol=1e-8)
    with pytest.raises(ValueError):shrink_offset(x[:3],ref,genes)


def test_loo_offset_favors_persistent_shift():
    assert tune_offset(np.ones((4,42)))==1
    assert tune_offset(np.zeros((4,42)))==0


def test_two_way_uncertainty_reselects_the_best_rival():
    from organoid_fewshot_v3_score import comparison
    mine=np.ones((3,4));rival=np.full_like(mine,2.);v=comparison(mine,{'A':rival,'B':rival+1})
    assert v['best']=='A' and v['gain']==1
    np.testing.assert_allclose(v['two_way_ci95'],[1,1]);assert v['rank']==1


def test_held_calibration_selects_the_constituent_and_rejects_spurious_rna():
    from organoid_fewshot_v3_refine import choose_weights
    a=np.ones((4,5)); y=np.zeros_like(a); e=y.copy()
    assert choose_weights(y,a,e,np.ones_like(a))==(1.,0.)
    assert choose_weights(y,e,a,np.ones_like(a))==(0.,0.)


def test_new_laboratory_fit_requires_four_distinct_calibration_donors():
    from predict_organoid_fewshot_v3 import validate_donors
    with pytest.raises(ValueError):validate_donors(['a','a','b','c'],['q'])
    with pytest.raises(ValueError):validate_donors(['a','b','c','d'],['b'])
    validate_donors(['a','b','c','d'],['q','w'])
