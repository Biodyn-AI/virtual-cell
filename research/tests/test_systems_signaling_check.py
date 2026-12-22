"""Known-answer and leakage checks for the historical activity assessment."""
import csv
from io import StringIO
import numpy as np
import pytest

from scripts import systems_signaling_check as sc


def test_catalog_is_locked_and_free_of_clamps():
    assert set(sc.PANELS['core'])=={'CHEK1','JUN','RAF1','GYS1','PDPK1','TSC2'}
    assert len(sc.PANELS['all'])==10 and len(set(sc.PANELS['all']))==10
    assert not set(sc.PANELS['all'])&{'MAPK1','MAPK3','AKT1','AKT2','YAP1'}
    assert sum(bool(t.total) for t in sc.SITES)==7
    a=sc.SITES[0]
    row=dict(MDD_style=a.marker,MDD=a.marker+'-R-V',Symbols=a.gene,Sites=a.site,Effect='a')
    sc.validate_marker(row,a)
    for field in ('MDD_style','MDD','Symbols','Sites','Effect'):
        with pytest.raises(ValueError):
            sc.validate_marker(dict(row,**{field:'different'}),a)


def test_select_lands_on_exact_clocks_and_nodes():
    axis=np.array(list(reversed(sc.PANELS['all'])))
    times=np.array([0,*reversed(sc.MINUTE)])
    values=np.arange(60).reshape(6,10)/100.
    aligned=sc.select(axis,times,values)
    np.testing.assert_array_equal(aligned,values[1:][::-1,::-1].T)
    for bad_axis,bad_times in [(axis[:-1],times),(np.repeat('ABC',10),times),(axis,times+1)]:
        with pytest.raises(ValueError):
            sc.select(bad_axis,bad_times,values)
    with pytest.raises(ValueError):
        sc.select(axis,times,values*np.nan)


def test_read_only_selected_cells_in_matching_arms_and_times():
    names=['Gys_pS641','Gys']
    rows=[['antibody','drug_1']+[f'{k}_{t}' for t in reversed(sc.HOURS) for k in ('PBS','EGF')]]
    for multiplier,label in enumerate(names,1):
        rows.append([label,'not accessed']+[str(s) for t in reversed(sc.HOURS) for s in (1,1+multiplier*t)])
    rows.append(['other',*(['not accessed']*(len(rows[0])-1))])
    def dump(rows):
        f=StringIO()
        csv.writer(f).writerows(rows)
        return f.getvalue().encode()
    got=sc.read_matrix(dump(rows),names)
    np.testing.assert_array_equal(got['Gys_pS641'],sc.HOURS)
    np.testing.assert_array_equal(got['Gys'],2*np.array(sc.HOURS))
    for bad in (rows[:2],rows+[rows[1]],rows[1:]):
        with pytest.raises(ValueError):
            sc.read_matrix(dump(bad),names)
    rows[1][2]='nan'
    with pytest.raises(ValueError):
        sc.read_matrix(dump(rows),names)
    marker=next(t for t in sc.SITES if t.gene=='GYS1')
    np.testing.assert_array_equal(sc.orient(marker,got,False),-np.array(sc.HOURS))
    np.testing.assert_array_equal(sc.orient(marker,got,True),np.array(sc.HOURS))
    with pytest.raises(ValueError):
        sc.orient(next(t for t in sc.SITES if t.gene=='JUN'),got,True)


def test_gain_ceiling_uses_weighted_median_and_never_rescales_the_nominee():
    p=np.array([.01,-.02,.1,.7,0.])
    y=np.array([.25,-.1,-.8,.14,.4])
    original=p.copy()
    fit=sc.ceiling(y,p)
    assert fit['gain']==pytest.approx(.2)
    assert fit['mae']==pytest.approx(np.mean(abs(y-.2*p)))
    assert sc.ceiling(y,y*0)['gain']==0.
    assert sc.ceiling(y,-y)['gain']==0.
    np.testing.assert_array_equal(p,original)


def test_decision_direction_and_assigned_null():
    p=np.array([[.1,.2],[-.2,.3]])
    y=np.array([[.2,.1],[-.1,.5]])
    exact=sc.assignments(y,p)
    assert exact['draws']==2 and exact['tail']==.5
    assert exact['mae']==pytest.approx(.5*np.mean(abs(y-p))+.5*np.mean(abs(y-p[::-1])))
    summary=sc.describe(np.array([1.,0.,-.5,.01]),np.array([.4,.1,.5,1.]),np.array([1.,.2,1.,.09]))
    assert summary['direction']==pytest.approx(.625)
    assert summary['substantial_direction']==.5
    assert sc.describe(np.zeros_like(p),y,y)['direction']==.5


def test_weighted_bootstrap_reselects_averages_and_recomputes_shuffle():
    y=np.array([[.1,.3],[-.3,.5],[.6,.01]])
    predictions={'637.full':y*.9,'old':np.array([[.1,.31],[-.5,.4],[0.,0.]]),
                 'zero':np.zeros_like(y),'second':np.array([[.3,.5],[-.3,.5],[.6,.01]])}
    groups=np.array([[0,1,2],[0,0,1],[2,2,2]])
    weights=np.stack([np.bincount(g,minlength=3)/3 for g in groups])
    got=sc.resampled(y,predictions,weights)
    assert np.argmin([got[k][1] for k in ('old','second')])!=np.argmin([got[k][2] for k in ('old','second')])
    for j,g in enumerate(groups):
        own=predictions['637.full'][g]
        fixed=[np.mean(abs(y[g]-v[g])) for k,v in predictions.items() if k!='637.full']
        pooled=np.mean(abs(y[g]-own.mean(0)))
        assert got['pooled'][j]==pytest.approx(pooled)
        assert got['field'][j]==pytest.approx(min(fixed+[pooled]))
        assert got['shuffle'][j]==pytest.approx(np.mean(abs(y[g,None,:]-own[None,:,:])))
        assert got['inverted'][j]==pytest.approx(np.mean(abs(y[g]+own)))


def test_evaluate_all_diagnostics_and_detect_nonfinite_values():
    bank={name:np.zeros((10,5)) for name in sc.METHODS}
    values={s.marker:np.arange(5)*s.sign/10 for s in sc.SITES}
    values.update({s.total:np.zeros(5) for s in sc.SITES if s.total})
    bank['637.full'][0]=np.tanh(np.arange(5)/20)
    block=sc.evaluate(sc.SITES[:3],values,bank,False)
    assert block['genes']==['CHEK1','JUN','RAF1']
    assert block['assignment']['draws']==6
    assert len(block['comparisons']['field']['omissions'])==3
    assert block['comparisons']['field']['winner']=='pooled'
    assert block['check_gap']<1e-12
    assert '637.full' in block['ceiling'] and 'field' not in block['ceiling']
    assert '637.full' not in block['comparisons']
    values['Chk1_pS296'][0]=np.inf
    with pytest.raises(ValueError):
        sc.evaluate(sc.SITES[:3],values,bank,False)
