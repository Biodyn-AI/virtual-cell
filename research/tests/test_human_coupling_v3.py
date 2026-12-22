import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from human_coupling_v3 import CHANNELS, channel_blocks, drug_key, perturbations


def test_channel_block_uses_nanometres_and_preserves_no_fit():
    row={key+suffix:value for key in CHANNELS for suffix,value in [('IC50',100.),('h',1.)]}
    row['ItoIC50']=row['Itoh']=0
    b=channel_blocks(row,0.1)
    np.testing.assert_array_equal(b,[.5,.5,.5,.5,.5,.5,0])
    assert np.all(channel_blocks(row,0)==0)
    row['CaLh']=0
    with pytest.raises(ValueError):
        channel_blocks(row,.1)


def test_ablations_change_only_intended_channels():
    b=np.arange(1,8)/10
    keep=perturbations(b,'no_calcium')
    assert keep['ICaLPCa_multiplier']==1 and keep['IKr_multiplier']==.9
    assert keep['Itos_multiplier']==keep['Itof_multiplier']==.3 or np.isclose(keep['Itos_multiplier'],.3)
    herg=perturbations(b,'herg_only')
    assert herg['IKr_multiplier']==.9 and all(v==1 for n,v in herg.items() if n!='IKr_multiplier')
    assert drug_key('D,l,Sotalol')==drug_key('D,l Sotalol')=='sotalol'


def test_site_means_give_equal_weight_to_labs_and_cell_types():
    import pandas as pd
    from human_coupling_v3_score import collapse_sites
    rows=pd.DataFrame({'drug':['x']*5,'dose':[1]*5,'site':[2,2,2,2,4],
                       'cell':['a','a','a','b','a'],'value':[10,10,10,30,40]})
    assert collapse_sites(rows).loc[('x',1)]==30


def test_centered_kernel_and_linear_model_predict_zero_effect_at_zero_block():
    from human_coupling_v3_score import estimate
    x=np.array([[.5,0],[.8,.4],[0,.3]])
    for gamma in (None,1.):
        y=estimate(x,[3.,9.,-1.],np.zeros((1,2)),.1,gamma)
        assert abs(y[0])<1e-12


def test_fda_control_and_herg_block_use_native_divisors():
    from human_coupling_v3_fda import constants
    par={'GKrfc':1.,'GNaLfc':1.,'GNafc':1.,'GKsfc':1.,'GK1fc':1.,'PCafc':1.,'Gtofc':1.,'T':0.,'Kmax':0.,'Kt':0.,'Ku':0.,'n':1.,'halfmax':1.,'Vhalf':1.}
    b=np.array([.5,.4,.3,.2,.1,.25,.6]);p=constants(par,b,None)
    assert p['GKrfc']==pytest.approx(1.1/1.114/.5) and p['PCafc']==pytest.approx(1/1.007/.6)
    kinetic=constants(par,b,{'Kmax':2.,'Ku':.001,'n':1.,'halfmax':3.,'Vhalf':-20.})
    assert kinetic['GKrfc']==pytest.approx(1.1/1.114) and kinetic['Kt']==3.5e-5


def test_calcium_aggregate_preserves_direction_and_site_specific_threshold():
    from human_coupling_v3_calcium import classify, strongest
    assert strongest([4,-7,3,6])==-7
    assert classify(-7,5)=='Short' and classify(-7,10)=='NE' and classify(4,4)=='NE'


def test_drug_block_bootstrap_ranks_reproduce_explicit_repetition_with_ties():
    from scipy.stats import spearmanr
    from human_coupling_v3_audit import weighted_rank_corr
    y=np.array([4.,1.,1.,6.]);x=np.array([0.,2.,1.,1.]);w=np.array([[2,1,1,3],[1,1,1,1]])
    expected=[spearmanr(np.repeat(y,row),np.repeat(x,row)).statistic for row in w]
    np.testing.assert_allclose(weighted_rank_corr(y,x,w),expected)


def test_prior_dose_interpolation_validates_zero_and_constant_limits():
    from human_coupling_v3_prior import interpolate
    np.testing.assert_allclose(interpolate([1,100],[10,30],[0, .5,1,10,100,200]),[0,5,10,20,30,30])
