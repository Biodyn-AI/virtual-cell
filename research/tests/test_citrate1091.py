import numpy as np
import pytest
from scripts import citrate1091 as m


def test_tail_probabilities_and_rearrangement():
    p=np.array([[.25,.25,0,.25,0,.25]])
    np.testing.assert_allclose(m.tails(p),[[.75,.5,.5,.25,.25]])
    np.testing.assert_allclose(m.shares(m.tails(p)),p)
    q=m.shares(np.array([[-1,.3,1.3,1.1,.8]]))
    assert q.min()>=0 and q.sum()==pytest.approx(1)


def test_quarantine_both_texas_series_and_unknown_input():
    for target,labels in [('Michigan',{'Texas':0}),('Kidney',{'Texas':0,'Michigan':0}),
                          ('Texas',{'Kidney':0}),('unknown',{'Michigan':0})]:
        with pytest.raises(ValueError):
            m.transfer({},labels,target,None,None)


def test_clipping_is_symmetric_and_preserves_chemical_agreement():
    a=np.array([.3,-.4,.15])
    b=np.array([-.2,.25,.15])
    e=np.array([-3.,2.,.28])
    np.testing.assert_allclose(m.limit(a,b,e),[-.2,.25,.15])
    np.testing.assert_allclose(m.limit(b,a,np.zeros_like(e)),(a+b)/2)


def test_identical_tissue_pairs_predict_normal_and_permutation_never_crosses_part():
    q=np.array([[.5,.1,.2,.2,.4,.1,.2,.1,.2,.2],[.4,.2,.3,.1,.5,.2,.1,.1,.1,.1]])
    x=np.repeat(q,2,axis=0)
    y=np.eye(6)[:4]
    w=np.full(4,.25)
    part=np.repeat([949,951],2)
    order=m.permutation(part)
    np.testing.assert_equal(part[order],part)
    np.testing.assert_equal(sorted(order),list(range(4)))
    rng=np.random.default_rng(42)
    companion=np.hstack([rng.dirichlet(np.ones(n),4) for n in (4,5,6,4,5,6)])
    encoded=m.base.encode(companion,x[:,9])
    packet=dict(t=encoded,r=encoded,m=x[:,9],known=np.full((4,6),1/6),d=np.arange(4))
    bank,info=m.transfer(dict(Michigan=packet,Texas=packet),{'Michigan':y*x[:,[-1]]},
                         'Texas',(x,y,w,part),packet['known']*x[:,[-1]])
    for p in bank.values():
        np.testing.assert_allclose(p,packet['known']*x[:,[-1]],atol=1.e-10)
    np.testing.assert_allclose(info['bounded'],0.,atol=1.e-12)
