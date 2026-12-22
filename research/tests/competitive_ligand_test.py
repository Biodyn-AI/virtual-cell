import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_fate_rates_reproduce_egf_and_invert_for_btc_and_tgfa():
    from competitive_ligand_native import trafficking
    assert trafficking('EGF')==pytest.approx((1.,1.,1.))
    assert trafficking('BTC')==pytest.approx((2.,.1,1.9))
    assert trafficking('TGF')==pytest.approx((1.,1.9,.1))


def test_shape_removes_each_separate_assay_offset_and_gain():
    from competitive_ligand import shape
    x=np.array([[1.,2.,3.],[.5,2.,1.]])
    np.testing.assert_allclose(shape(x),shape(x*np.array([[2.],[5.]])+np.array([[-3.],[4.]])))
