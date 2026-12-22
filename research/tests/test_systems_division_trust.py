import numpy as np
from scripts import systems_division_trust as model


def test_leaf_reduction_matches_literal_fit():
    rng = np.random.default_rng(38)
    n = 21
    p,r,g,u,t,s,m = rng.random((7,37))
    y = (rng.random(n)<.2).astype(float)
    f = rng.integers(0,4,n)
    x = model.design(p,r,g,u,t,s,m)
    for d in (0,2,4,8):
        top,bottom = model.products(x,p,r,y,f,d)
        w = np.array([n/len(set(f))/sum(f==k) for k in f])
        z = model.weight(top,bottom,.25)
        signs = np.random.default_rng(981).choice([-1,1],(48,2,8))
        for i in [0,6,9,15]:
            same = np.zeros(n)
            for pair in signs:
                cell = np.ones(n,bool)
                for direction in pair:
                    score = x[:,:d]@direction[:d]
                    cut = np.quantile(score[:n],[.25,.5,.75])
                    cell &= (score[:n,None]>=cut).sum(1)==sum(score[n+i]>=cut)
                same += cell/48
            change = r[:n]-p[:n]
            expected = sum(w*same*change*(y-p[:n]))/(.25+sum(w*same*change**2))
            np.testing.assert_allclose(z[i],np.clip(expected,0,.5),atol=2.e-14,rtol=0.)


def test_no_information_and_no_future_query_effect():
    rng = np.random.default_rng(125)
    seq = rng.dirichlet(np.ones(6),size=(3,24))
    p = rng.random(24)
    g = rng.random(24)
    f = np.tile([7,3,7,3],6)
    h = np.repeat([24,26,44,46,48,50],4)
    y = rng.integers(0,2,16)
    a = rng.random(8)
    matrix,w = model.predict(p,g,seq,y,f,h,a)
    assert matrix.shape==(8,11)
    assert w.min()>=0 and w.max()<=.5
    seq[:,20:] = seq[:,20:,::-1]
    second,_ = model.predict(p,g,seq,y,f,h,a)
    np.testing.assert_array_equal(matrix[:4],second[:4])
    np.testing.assert_array_equal(model.weight(np.zeros(4),np.zeros(4),.25),0.)
