from pathlib import Path
import numpy as np
import pytest
from scripts import systems_cd4_public as p


class Engine:
    assets=Path('/unused')

    def regressor(self,**kwargs):
        self.args=kwargs
        return self

    dpt_constructor=regressor

    def fit(self,x,y):
        self.train=(x,y)
        self.calls=[]

    def predict(self,q,**kwargs):
        self.calls.append((len(q),kwargs))
        return q[:,0]


@pytest.mark.parametrize('engine',['tabicl','dpt'])
def test_eight_in_order(engine):
    fake=Engine()
    x=np.arange(128*18,dtype=float).reshape(128,18)
    y=(np.arange(128)+.5)/128
    q=np.arange(1057*18,dtype=float).reshape(1057,18)
    r=p.predict(fake,engine,x,y,q)
    np.testing.assert_array_equal(r,q[:,0])
    np.testing.assert_array_equal(fake.train[0],x)
    np.testing.assert_array_equal(fake.train[1],y)
    assert fake.args['device']=='cpu'
    if engine=='tabicl':
        assert fake.args['n_estimators']==8 and fake.args['random_state']==42
        assert fake.args['n_jobs']==fake.args['batch_size']==1 and fake.args['kv_cache']
        assert fake.calls==[(n,{'output_type':'mean'}) for n in (512,512,33)]
    else:
        assert fake.calls==[(1057,dict(output_type='mean',n_ensembles=8,context_size=128,
                                       seed=42,batch_size=4096))]


def test_six_markers_in_original_person_order():
    rng=np.random.default_rng(42)
    x=rng.poisson(1.3,(2,128,6))
    y=rng.poisson(.7,(2,128))
    q=[rng.poisson(1.4,(n,6)) for n in (201,319)]
    a,b,c=p.matrices(x,y,q)
    assert (a.shape,b.shape,c.shape)==((256,18),(256,),(520,18))
    np.testing.assert_allclose(a[:,12:],np.log1p(x.reshape(-1,6))/2)
    np.testing.assert_allclose(c[:,12:],np.log1p(np.vstack(q))/2)
    for i in range(2):
        np.testing.assert_array_equal(b[128*i:128*(i+1)],p.inputs.ranks(y[i]))
    with pytest.raises(ValueError):
        p.matrices(x,y,q[:1])


def test_reject_out_of_scope_site_before_any_reads():
    with pytest.raises(ValueError):
        p.issue('Reserved','dpt','0'*64)
    with pytest.raises(ValueError):
        p.issue('CAVA','other','0'*64)
