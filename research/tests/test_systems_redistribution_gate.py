import numpy as np
import pytest

from scripts import systems_redistribution_gate as gate
from vhcell import systems_redistribution_gate as model


def toy(r=3):
    rng = np.random.default_rng(805)
    groups = np.repeat(np.arange(4),80)
    support = rng.integers(0,2,size=len(groups))
    raw = rng.poisson(12., (len(groups),2,2,r))
    cache = {}
    for key in gate.HOLDS:
        rows = np.flatnonzero(np.isin(groups,key))
        width = 21 if len(key)==3 else 22
        cache[key] = (rows,rng.normal(size=(len(rows),r,width))*.12)
    return raw,groups,support,cache


@pytest.mark.parametrize('r',[2,3,4])
def test_exclude_outer_from_every_level(r):
    raw,g,s,cache = toy(r)
    first,info = gate.forecast(raw,g,s,cache,.1,2)
    raw[g==2,1] += 2000
    raw[g==2,0,:,1:] += 1000
    second,again = gate.forecast(raw,g,s,cache,.1,2)
    assert info==again
    assert list(first)==model.METHODS
    for name in first:
        np.testing.assert_array_equal(first[name][:,0],second[name][:,0])
    assert np.any(first['conditional_adjustment'][:,1:]!=second['conditional_adjustment'][:,1:])


def test_second_layer_excludes_both_groups():
    raw,g,s,cache = toy()
    before = gate.regional(raw,g,s,cache,(0,3),1.)
    raw[np.isin(g,[0,3]),1] += 600
    after = gate.regional(raw,g,s,cache,(0,3),1.)
    np.testing.assert_array_equal(before,after)
    assert before.shape==(160,3,4)
    np.testing.assert_equal(before[:,:,0],cache[0,3][1][:,:,21])
    np.testing.assert_equal(before[:,:,2],cache[0,3][1][:,:,18])


def test_projected_median_and_original_order():
    raw,g,s,cache = toy()
    cache[0,1] = cache[0,1][0][::-1],cache[0,1][1]
    with pytest.raises((AssertionError,ValueError)):
        gate.regional(raw,g,s,cache,(0,),.1)


def test_reference_and_controls():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(500,3,6))
    p = rng.normal(size=(500,3,4))
    np.testing.assert_allclose(model.anchor(p),.5*p[:,:,0]+.25*(p[:,:,1]+p[:,:,2]))
    y = .2*p[:,:,0]+.3*p[:,:,1]+.5*p[:,:,2]
    predictions,info = model.adjust(p,x,support=np.zeros(500),y=y,
                                   query=p[:10],assay=x[:10],flags=np.zeros(10),q=.1)
    np.testing.assert_allclose(info['three_convex'],[.2,.3,.5],atol=1.e-4)
    np.testing.assert_allclose(predictions['three_convex'],y[:10],atol=1.e-4)
    assert list(predictions)==model.METHODS


def test_identical_input_and_zero_floor():
    rng = np.random.default_rng(18)
    p = rng.normal(size=(300,2,4))
    x = rng.normal(size=(300,2,6))
    y = rng.normal(size=(300,2))
    assay = x[:9].copy()
    assay[:3,:,:2] = -np.log2(11.)
    def fit(now,query):
        return model.adjust(now,x,np.ones(300),y,query,assay,np.ones(9),.1)[0]
    a = fit(p,p[:9])
    p[:,:,-1] += 3.
    b = fit(p,p[:9])
    for name in ('conditional_adjustment','constant_adjustment','no_rotation_adjustment',
                 'three_convex','three_calibrated'):
        np.testing.assert_array_equal(a[name],b[name])
    np.testing.assert_allclose(a['conditional_adjustment'][:3],model.anchor(p[:3]),atol=1.e-12)
    assert np.any(a['four_adjustment']!=b['four_adjustment'])


def test_affine_gradient():
    rng = np.random.default_rng(107)
    mat = rng.normal(size=(60,8))
    y = rng.normal(size=60)
    b = rng.normal(size=8)
    val,grad = model.objective(b,mat,y)
    assert val>0
    for i,delta in enumerate(np.eye(8)*1.e-5):
        d = model.objective(b+delta,mat,y)[0]-model.objective(b-delta,mat,y)[0]
        np.testing.assert_allclose(d/2.e-5,grad[i],atol=1.e-8)

def test_cache_order_and_reconstruction():
    raw,g,s,cache = toy()
    def triple(k):
        rows = np.flatnonzero(g!=k)
        return dict(train=np.flatnonzero(g==k),indices=rows,values=cache[tuple(sorted(set(range(4))-{k}))][1])
    def previous(held):
        rows,v = cache[held]
        return [dict(indices=rows,**dict(zip(gate.nested.LABELS[:11],v[:,:,:11].transpose(2,0,1)))),
                dict(indices=rows,**dict(zip(gate.nested.LABELS[11:15],v[:,:,11:15].transpose(2,0,1)))),
                dict(indices=rows,core=v[:,:,15:18],full=v[:,:,18:21]),
                dict(indices=rows,profile_median=v[:,:,21])]
    stages = gate.assemble(g,triple,previous)
    originals = np.empty((len(g),3,4))
    for k in range(4):
        originals[g==k] = gate.regional(raw,g,s,cache,(k,),.1)
    output,info = gate.predict(raw,g,s,stages,.1,originals)
    assert output.shape==(8,len(g),3)
    assert all(value['max_error']==0. for value in info.values())
    originals[0,0,0] += .001
    with pytest.raises(AssertionError):
        gate.predict(raw,g,s,stages,.1,originals)


def test_wrong_run_rejected():
    with pytest.raises(ValueError):
        gate.run('other','0'*64,'0'*64)

@pytest.mark.parametrize('tag,key', [('serum','Trento_primary'),('oxygen','Barcelona_primary'),
                                    ('drug','Colorado_primary')])
def test_authenticated_historical_layouts(tag,key):
    if not gate.BASE.is_dir():
        pytest.skip('External assay archives not mounted')
    previous,original = gate.frozen(tag,key)
    parts = previous((0,2))
    for part in parts:
        np.testing.assert_equal(part['indices'],np.flatnonzero(np.isin(original['groups'],[0,2])))
