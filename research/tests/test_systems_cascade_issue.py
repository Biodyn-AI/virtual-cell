from pathlib import Path
import numpy as np
import pytest

from scripts.systems_cascade_issue import access, combine, controls, predictions, split, validate_clocks


def test_locked_laboratory_permissions_and_manchester_stays_blind():
    assert split('Manchester')==(['GSE33538','GSE53405','GSE69822'],['E-MTAB-9881'])
    assert split('Kiselev')==(['GSE33538','GSE53405'],['GSE69822'])
    assert split('Weizmann')==(['GSE69822'],['GSE33538','GSE53405'])
    with pytest.raises(ValueError):
        split('Wolfer')
    for receiver in ('Kiselev','Weizmann','Manchester'):
        hook = access(Path('/source'),Path('/extra'),receiver)
        for key in (*split(receiver)[0],'GSE14987'):
            path = ('/extra/' if key=='GSE14987' else '/source/')+'score_only/'+key+'.npz'
            hook('open',(path,))
        for key in set(split(receiver)[1]+['E-MTAB-9881','GSE282654']):
            with pytest.raises(PermissionError):
                hook('open',('/source/score_only/'+key+'.npz',))
        if receiver=='Kiselev':
            with pytest.raises(PermissionError):
                hook('open',('/source/GSE69822_RNA-Seq_Raw_Counts.txt.gz',))


def test_combining_variances_with_anchor_and_paired_programs():
    v = np.array([[1.,-1.],[2.,-3.]])
    obs = [(np.array([10,20]),v,np.tile(np.eye(2),(2,1,1)),np.array([.5,2.]),'A'),
           (np.array([30]),v[:,:1],np.ones((2,1,1)),np.ones(2),'A')]
    h = np.array([3.,np.nan])
    times,y,e,g = combine(obs,h,'paired')
    np.testing.assert_array_equal(times,[10,20,30,120])
    np.testing.assert_allclose(y,[[2,-2,1,5],[1,-1.5,2,np.nan]])
    np.testing.assert_array_equal(g,[0,0,0,1])
    np.testing.assert_allclose(e[0],np.diag([4.,4.,1.,(.16/.6)**2]))
    t,_,_,ids = combine(obs,h,'no_anchor')
    assert list(t)==[10,20,30] and list(ids)==[0,0,1]
    with pytest.raises(ValueError):
        validate_clocks(['X','Y'],[{'gene':'X','delay_min':2,'rna_half_min':3}])


def test_source_controls_hold_last_knot_and_handle_missing_anchors():
    t = np.array([10,30])
    y = np.array([[.2,np.nan],[0.,-.1]])
    x = [(t,y,np.tile(np.eye(2),(2,1,1)),np.array([.5,.25]),'A')]
    arms = controls(x,[y],np.array([np.nan,.6]),np.array([5,90]))
    np.testing.assert_allclose(arms['cascade_linear'],[[.1,.2],[0.,-.1]])
    np.testing.assert_allclose(arms['cascade_calibrated'],[[.2,.4],[0.,-.4]])
    np.testing.assert_allclose(arms['cascade_blend'],[[.1,.2],[.5,.3]])


def test_prediction_function_changing_only_anchor_preserves_source_only_arms():
    n = 64
    genes = np.array([str(i) for i in range(n)])
    times = np.array([15,40,90])
    h = np.full(n,180.)
    history = np.array([[0.,0.,0.],[8.,1.,2.],[300.,.1,.6]])
    rng = np.random.default_rng(99)
    y = rng.normal(size=(n,len(times)))*.25
    rates = {'GSE69822':{'local':np.ones(n)},'GSE33538':{'local':np.full(n,.4)}}
    def run(anchor):
        return predictions({'GSE69822':(genes,times,y)}, {'GSE33538':times},h,h/18,
                           history,rates,None,anchor)['GSE33538']
    left = run(np.zeros(n))
    right = run(rng.normal(size=n))
    for k in ('cascade_no_anchor','cascade_linear','cascade_calibrated','cascade_empirical'):
        np.testing.assert_array_equal(left[k],right[k])
    assert np.abs(left['cascade']-right['cascade']).sum()>0
    assert all(v.shape==y.shape and np.isfinite(v).all() for v in left.values())
