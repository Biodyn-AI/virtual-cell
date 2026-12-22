import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from pancrispr_paired_coverage import masks,order_source


def test_coverage_panels_are_nested_fixed_budget_and_remove_informative_landmarks():
    common=np.arange(7,192);ranked=np.arange(192);panels=masks(common,ranked)
    assert len(panels)==19
    for i in range(8):
        a=set(panels['random_173_'+str(i)]);b=set(panels['random_182_'+str(i)])
        assert len(a)==173 and len(b)==182 and a<b<set(common)
    np.testing.assert_array_equal(panels['informative_deleted_173'],np.arange(19,192))


def test_source_informativeness_uses_columnwise_standardization():
    rng=np.random.default_rng(16);x=rng.normal(size=(90,5));y=x[:,[2]]*np.array([[.25,2.,8.]])
    assert order_source(x,y)[0]==2
