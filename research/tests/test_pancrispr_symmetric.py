import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pancrispr_symmetric import samples


def test_symmetric_training_draws_equalize_unique_donors_in_each_bin():
    bins=np.repeat(np.arange(4),100);y=np.ones((3,len(bins)));y[0,0]=np.nan
    rows,cols=samples(y,bins,np.array([.5,.5,1.]))
    assert np.isfinite(y[rows,cols]).all()
    for b in range(4):
        counts=np.bincount(rows[bins[cols]==b],minlength=3)
        assert counts[0]==counts[1] and counts[0]+counts[1]==counts[2]
    again=samples(y,bins,np.array([.5,.5,1.]))
    for left,right in zip((rows,cols),again):np.testing.assert_equal(left,right)
