from itertools import product
import numpy as np
from scripts import division1047 as m


def test_forward_backward_matches_all_paths_including_a_single_step():
    a,e = m.initial()
    assert a.shape==(6,6) and e.shape==(6,9)
    for symbols in ([4],[0,4,3],[2,8,2,1]):
        total,ta,te = 0.,np.zeros_like(a),np.zeros_like(e)
        for path in product(range(6),repeat=len(symbols)):
            probability = np.prod([e[k,c] for k,c in zip(path,symbols,strict=True)])/6
            probability *= np.prod([a[i,j] for i,j in zip(path,path[1:])])
            for i,j in zip(path,path[1:]):
                ta[i,j] += probability
            for i,c in zip(path,symbols,strict=True):
                te[i,c] += probability
            total += probability
        transition,emission = m.expect(np.array([symbols]),a,e)
        np.testing.assert_allclose(transition,ta/total,atol=1.e-14)
        np.testing.assert_allclose(emission,te/total,atol=1.e-14)


def test_discretization_does_not_read_missing_prefix_or_estimate_on_queries():
    raw = np.zeros((2,33,2))
    raw[:,0] = [.125,-.125]
    raw[:,4] = [-.1,.1]
    count = np.array([5,9])
    codes,scale = m.symbols(raw,count,1,4)
    np.testing.assert_allclose(scale,.225)
    np.testing.assert_equal(codes[0],[-1]*7+[4])
    np.testing.assert_equal(codes[1],[-1]*6+[4,4])
    raw[0,5:] = 900.
    raw[1,0] = [9.,-9.]
    changed,again = m.symbols(raw,count,1,4)
    np.testing.assert_equal(changed[0],codes[0])
    np.testing.assert_equal(again,scale)
    assert changed[1,-1]==6


def test_no_latest_symbol_in_prior_and_no_padding_dependence():
    a,e = m.initial()
    x = np.array([[-1,-1,0,4],[-1,-1,0,8],[-1,-1,-1,6]])
    prior = m.forecast(x,a,e)
    np.testing.assert_equal(prior[0],prior[1])
    np.testing.assert_allclose(prior[2],1./6)
    np.testing.assert_allclose(prior[0],e[:,0]@a/e[:,0].sum())
    np.testing.assert_allclose(prior,m.forecast(x[:,2:],a,e))


def test_control_moves_whole_posteriors_within_an_image():
    tokens = np.array([[j,4] for j in range(6)])
    ids = dict(field=np.array([1,1,2,1]),hour=np.array([7,7,7,7]))
    sample = dict(n=2,codes=[tokens],ids=ids)
    m.prepare(sample,[np.column_stack(m.initial())[None]])
    q,rotated,_ = sample['levels'][0]
    np.testing.assert_equal(rotated,q[[1,0,5,2,4,3]])
