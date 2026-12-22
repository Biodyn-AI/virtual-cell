import numpy as np
from repeat_p21_probability109_score import summarize


def test_reselection_and_field_groups_use_physical_unit():
    y=np.zeros(6);q=np.broadcast_to(np.array([0.,2.,4.,3.])[None,:,None],(6,4,9)).copy()
    f=np.array(['a','a','a','b','b','b'])
    names=['mixture','mixture_without_kinetics','mixture_constant_forcing','whole_kinetic_feature_removal']
    out=summarize(y,np.zeros(6),np.ones(6),q,names,draws=64,fields=f)
    assert out['registered']['gain']==1. and out['registered']['strongest']=='mixture_without_kinetics'
    assert out['expanded']['cell_95']==[1.,1.] and out['field_subset']['fields']==2
    assert out['metrics']['mixture']['coverage80']==1. and out['metrics'][names[1]]['raw_pinball']==1.


def test_decile_losses_reproduce_primary_gain_and_split_strict_interval_misses():
    y = np.array([-1., 0., 4., 8., 9.])
    q = np.tile(np.arange(9), (len(y), 3, 1)).astype(float)
    q[:, 1, :] += 1
    names = ['mixture', 'mixture_without_kinetics', 'whole_kinetic_feature_removal']
    report = summarize(y, np.zeros(len(y)), np.ones(len(y)), q, names, draws=32)
    model, control = [report['metrics'][name] for name in names[:2]]
    assert model['below_interval80'] == model['above_interval80'] == .2
    assert model['coverage80'] == .6
    difference = np.subtract(control['normalized_decile_pinball'], model['normalized_decile_pinball'])
    np.testing.assert_allclose(difference.mean(), report['registered']['gain'])
