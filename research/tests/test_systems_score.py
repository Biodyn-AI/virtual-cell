import numpy as np
from scripts.systems_score import panel, mixtures, resample


def test_unmodeled_approved_proteins_have_zero_forecasts_and_nan_truth_is_ignored():
    y = np.array([[1.,np.nan],[3.,5.],[7.,9.]])
    forecasts = np.array([[[1.,2.]],[[0.,0.]]])
    groups = {'X':'1','Y':'2'}
    pack = panel(('X','Y','Z'),y,groups,['X'],forecasts,True)
    obs,est,chrom = pack
    np.testing.assert_array_equal(chrom, ['1','2'])
    np.testing.assert_array_equal(obs,y[:2])
    np.testing.assert_array_equal(est[:,1],np.zeros((2,2)))
    assert panel(('X','Y','Z'),y,groups,['X'],forecasts,False)[0].shape==(1,2)


def test_nominee_pairs_are_only_in_sensitivity_and_preserve_order():
    curves = np.array([[[0.,0.]],[[4.,4.]],[[1.,1.]]])
    keys, values, n = mixtures(['zero','four','joint'],curves)
    assert len(keys)==3+3*3 and n==2+3
    np.testing.assert_array_equal(values[2:5,0,0],[3.,2.,1.])
    np.testing.assert_array_equal(values[n,0,0], [1.,1.])
    assert keys[n]=='joint'


def test_pooled_labs_reselect_chromosomes_and_respect_missing_group():
    y = np.array([[1.],[2.],[3.]])
    p = np.array([y*0.,y*.5,y*.95])
    trials = [(y,p,np.array(['1','2','3'])),(y,p,np.array(['1','2','3']))]
    rows = resample(trials,['zero','half','joint'],'joint',{'all':['zero','half']},600)
    assert rows[0]['gain']>.89
    np.testing.assert_allclose(rows[0]['loss'],.1)
    assert rows[0]['winner']=='half'
    np.testing.assert_allclose(rows[0]['omissions'], [1.125,.9,.675])
