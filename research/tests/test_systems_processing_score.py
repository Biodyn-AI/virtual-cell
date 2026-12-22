"""Source-only controls include RNA transfer and translation without resource competition."""
import numpy as np
from scipy.integrate import solve_ivp
import pytest

from scripts import systems_processing_score as sc
from vhcell.systems_field import build_field


@pytest.mark.parametrize('kind',['protein','rna'])
def test_scope_and_controls(kind):
    old=['zero']+[f'old{i}' for i in range(140 if kind=='protein' else 161)]
    extra=['699.'+k for k in sc.MODES]
    rival=['701.'+str(i) for i in range(56 if kind=='protein' else 28)]
    titles,spec=build_field(old+extra+rival)
    groups=sc.contests(titles,spec,old)
    expected=dict(field=62935,historical=39285,new=23650,empirical=1247,own_pairs=615)
    if kind=='protein':
        expected=dict(field=67310,historical=29751,new=37559,empirical=4845,own_pairs=636)
    assert {k:len(v) for k,v in groups.items()}==expected
    assert groups['field']==groups['historical']|groups['new']
    assert groups['own_pairs'].isdisjoint(groups['field'])
    assert set(groups['empirical'])<=groups['field']


def test_first_order_filter_against_continuous_reference():
    t=np.array([0.,20.,60.,120.,240.,480.])
    curves=np.array([[0.,0.],[1.,-.5],[.5,-1.],[.2,-.3],[1.,0.],[.5,.4]])
    rate=np.array([.032,.003])
    got=sc.direct_protein(curves,t,rate)
    for i in range(2):
        def rhs(s,x):
            return rate[i]*(np.interp(s,t,np.exp2(curves[:,i]))-x)
        reference=solve_ivp(rhs,[0.,480.],[1.],t_eval=t,rtol=1.e-10,atol=1.e-12,max_step=.4)
        np.testing.assert_allclose(got[:,i],np.log2(reference.y[0]),atol=2.e-8)
    np.testing.assert_equal(sc.direct_protein(0.*curves,t,rate),0.)


def test_pooled_bootstrap_and_stream(tmp_path):
    import json,gzip
    labels=['zero','701.raw','699.processing','699.no_loss']
    y=np.array([[.91],[.93],[.97]])
    pred=np.array([0.,.4,1.,1.4])[:,None,None]*np.ones_like(y)
    chrom=np.array(list('12X'))
    trials=[(y,pred,chrom),(y+.10,pred,chrom)]
    folder=tmp_path/'panel'
    report=sc.summarize_panel(trials,labels,labels[:1],build_field(labels),folder,['a','b'])
    full=json.loads(gzip.decompress((folder/'comparisons.json.gz').read_bytes()))
    assert len(full['losses'])==2 and full['series']==['a','b']
    rows=[r for r in report['comparisons'] if r['comparison']=='field']
    assert [r['draws'] for r in rows]==[16384,65536]
    for r in rows:
        np.testing.assert_allclose(r['loss'],.05)
        np.testing.assert_allclose(r['rival_loss'],.07)
        assert r['winner']=='25%:zero+699.no_loss'
        assert r in full['comparisons']
