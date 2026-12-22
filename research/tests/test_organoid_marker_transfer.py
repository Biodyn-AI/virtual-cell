from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from organoid_marker_transfer import marker_experts

def test_missing_tissue_category_and_source_only_feature_selection():
    r=np.random.default_rng(411)
    x=r.normal(size=(90,40)); q=r.normal(size=(3,40))
    y=np.column_stack([x[:,9],x[:,3]])*1.3
    train_t=np.array(['a','b']*45)
    bank=marker_experts(x,y,train_t,q,np.array(['new','a','b']),[9,3])
    assert np.isfinite(np.stack(list(bank.values()))).all()
    np.testing.assert_allclose(bank['cis_tissue'],q[:,[9,3]]*1.3,atol=.03)
    dup=marker_experts(x,y,train_t,q[[0,0]],np.array(['new','new']),[9,3])
    for key in bank:np.testing.assert_allclose(dup[key][0],bank[key][0],atol=1e-8)
