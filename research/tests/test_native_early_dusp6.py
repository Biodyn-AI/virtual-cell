import runpy
from pathlib import Path

import numpy as np
import pytest

f=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/native_early_dusp6.py'))


def test_instantaneous_birth_and_stock_use_distinct_baselines():
    trace=np.array([[1.,2.,0.,0.],[2.,2.,10.,20.]])
    a=f['outputs'](np,trace,(.01,.1,10,4,20,4))
    assert a['H']==pytest.approx([0.,2/3])
    assert a['RNA_fold']==pytest.approx([1.,2.])
    assert a['birth_fold']==pytest.approx([1.,(.01+.1*2/3)/.01])


@pytest.mark.parametrize('index',[0,1,2,3])
def test_invalid_reported_coordinate_rejected(index):
    z=np.ones((2,4));z[1,index]=-1.
    with pytest.raises(ValueError):
        f['outputs'](np,z,(.01,.1,10,4,20,4))
