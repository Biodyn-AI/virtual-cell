"""Small mathematical tests and hard information-boundary checks."""
import hashlib
import numpy as np
import pandas as pd
import pytest
import scripts.repeat_nci_pseudo as p


def test_synthetic_pseudo_queries():
    rows=pd.DataFrame(dict(center=np.arange(360),line=['A','B','C','D']*90,
                           pair=['1/2','1/3','3/5']*120,experiment='A',
                           plate=[str(i//3) for i in range(360)]))
    rows['response']=np.arange(len(rows))
    count=0
    for fold,selected,allowed in p.batches(rows):
        query=rows.loc[selected]
        count+=len(query)
        assert not query.pair.duplicated().any()
        assert not set(query.plate)&set(rows[allowed].plate)
        assert not set(zip(query.pair,query.line))&set(zip(rows[allowed].pair,rows[allowed].line))
        for pair,slot in zip(query.pair,query.center):
            eligible=rows[(rows.pair==pair)&rows.plate.map(lambda r:
                   int(hashlib.sha256(('nci-growth-pseudo-358-A/'+r).encode()).hexdigest()[:16],16)%8==fold)]
            wanted=min(eligible.center,key=lambda k:hashlib.sha256(('pseudo-line-358-'+str(k)).encode()).hexdigest())
            assert slot==wanted
    assert count==24
    other=list(p.batches(rows.assign(response=np.nan)))
    for (_,u,v),(_,a,b) in zip(other,p.batches(rows),strict=True):
        np.testing.assert_array_equal(u,a)
        np.testing.assert_array_equal(v,b)


def test_feedback_deduplicates_and_rotates():
    h=pd.DataFrame(dict(line=['A','A','A','B'],pair=['1/2','1/2','1/3','1/4'],
                           date='D',response=[88.,92.,94.,150.],a1=[99.,99.,115.,80.],b1=100.))
    pred={k:np.full(4,80.) for k in ('neural_direct','neural_nci','mean_neural')}
    q=pd.DataFrame(dict(line=['A'],pair=['1/4'],date=['D']))
    a=p.feedback(h,pred,q)
    b=p.feedback(h,pred,q,rotate=True)
    # First two records collapse to one residual 10. Another pair contributes 14.
    np.testing.assert_allclose(a[0,:4],np.full(4,12*2/7))
    np.testing.assert_allclose(a[0,4],14/6)
    np.testing.assert_allclose(b[0,:4],np.full(4,70/6))
    with pytest.raises(ValueError):
        p.feedback(h,pred,q.assign(response=0))
    with pytest.raises(ValueError):
        p.feedback(h,pred,q.assign(pair='1/2'))


def test_registered_weights_and_gate():
    frame=pd.DataFrame(dict(pair=['1','2','2','3','3'],line=['A','A','B','A','A'],
                            a1=[110,100,111,100,100],b1=[100]*5))
    np.testing.assert_allclose(p.weights(frame,False),np.array([2,1,1,1,1])/12.)
    np.testing.assert_allclose(p.weights(frame,True),np.array([2,1,5,1,1])/20.)
    np.testing.assert_allclose(p.gate(frame),[.75,.6,.6,.75,.75])


def test_raw_forecasts_isolate_validation_stack():
    bank={k:np.full(3,float(i)) for i,k in enumerate(['neural_direct','neural_nci','mean_neural',
                                                     'mean_boosting','nci','common_stack','curve_day'])}
    for blended in [False,True]:
        one=p.raw(bank,blended)
        other=p.raw(dict(bank,common_stack=np.full(3,np.inf),curve_day=np.full(3,np.nan)),blended)
        assert 'curve_day' not in one
        for key in one:
            np.testing.assert_array_equal(one[key],other[key])
        np.testing.assert_array_equal(one['neural_direct'],np.full(3,.5 if blended else 0.))
