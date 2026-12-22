"""Small independent, synthetic tests. Never load a receiving archive here."""
import numpy as np
import pandas as pd
import pytest
from scripts import repeat_nci_curves as c


def weighted(y, w):
    # Literal lower median, with sorted ties and no vectorization.
    total = sum(w)
    remaining = total / 2
    for val, mass in sorted(zip(y, w)):
        remaining -= mass
        if remaining <= 0:
            return val


def test_core_all_modes():
    rng = np.random.default_rng(42)
    x = rng.normal(60, 17, (11, 6))
    z = rng.normal(60, 17, (5, 6))
    y = rng.normal(size=(11,3))
    actual = c.core(x, y, z)
    for i, test in enumerate(z):
        d2 = [sum(((a-b)/15)**2 * (1 if k in (1,4) else .5)
                  for k,(a,b) in enumerate(zip(donor,test))) for donor in x]
        weights = [(1+d/2)**-2 for d in d2]
        for j, (labels, w) in enumerate(((y, weights), (np.roll(y,1,axis=0), weights), (y, [1]*11))):
            med = [weighted(row,w) for row in labels.T]
            delta = med - np.median(y,axis=0)
            np.testing.assert_allclose(actual[i,j], np.r_[med,delta,sum(w),sum(w)**2/np.dot(w,w)])
    equal = c.core(x[:2], np.array([[10,20,30],[2,8,90]]), z[:1])[0,2,:3]
    np.testing.assert_array_equal(equal, [2,8,30])


def row(idx,line,first,second,mono,growth,lot='x'):
    return dict(center=idx,line=line,first=first,second=second,pair='/'.join(sorted((first,second))),
                date='today',experiment='e'+str(idx),plate='p',lot_a=lot,lot_b=lot,dose_a=1.,dose_b=1.,
                response=growth, **dict(zip(c.a.MONO,mono,strict=True)))


def fixture():
    h = pd.DataFrame([row(1,'A','x','y',[90]*3+[80]*3,70.),
                      row(2,'A','y','x',[80]*3+[90]*3,72.),
                      row(3,'B','x','y',[100]*6,91.),
                      row(4,'C','x','y',[90]*3+[80]*3,30.,lot='mismatch'),
                      row(5,'Q','z','x',[100]*6,120.),
                      row(6,'B','z','x',[100]*6,110.)])
    q = pd.DataFrame([row(7,'Q','x','y',[90]*3+[80]*3,np.nan),
                      row(8,'A','x','v',[30]*6,np.nan)]).drop(columns='response')
    return h,q


def swapped(frame):
    out = frame.copy()
    for left,right in [('first','second'),('lot_a','lot_b'),('dose_a','dose_b'),
                       ('a0','b0'),('a1','b1'),('a2','b2')]:
        out[left] = frame[right]
        out[right] = frame[left]
    return out


def test_peer_roles_lot_order_and_missing():
    h,q=fixture()
    features=c.exposures(h,q)
    z=features['curve']
    np.testing.assert_allclose(z[0,0,:3],[71,-1,-9])
    np.testing.assert_array_equal(z[1],0)
    np.testing.assert_allclose(z[0,1,:3],[91,-9,-9])
    other=c.exposures(swapped(h.iloc[::-1]),swapped(q))
    for k in features:
        np.testing.assert_allclose(other[k],features[k])
    alone = c.exposures(h,q.iloc[:1])
    for k in features:
        np.testing.assert_allclose(alone[k],features[k][:1])


def test_date_center_and_missing():
    h,q=fixture()
    values=c.exposures(h,q)['date'][0]
    # At Q the only support is another pair x/z, with NCI residual 20.
    # The pair residual median (Q=20 and B=10) is 15. One record shrinks by 1/6.
    np.testing.assert_allclose(values[:3],np.array([20,5,20])/6.)
    q['date']='tomorrow'
    np.testing.assert_array_equal(c.exposures(h,q)['date'],0)


def test_illegal_support_and_hidden_truth():
    h,q=fixture()
    for bad in [q.assign(response=np.nan),q.assign(line=['A','A']),q.assign(plate='p',experiment='e1')]:
        with pytest.raises(ValueError):
            c.exposures(h,bad)


def test_swap_ties_and_design():
    h,q=fixture()
    mono=q[c.a.MONO].to_numpy().reshape(-1,2,3)
    bank={k:np.array([2.,3.])+j for j,k in enumerate(
          ['neural_direct','neural_nci','mean_neural','mean_boosting','common_stack','nci'])}
    analog=dict(peer=np.ones((2,7)),kernel=np.ones((2,5,2)),history=np.array([[.2,.3],[.4,.8]]))
    info=c.exposures(h,q)
    for arm in c.ARMS:
        for direct in (True,False):
            start,x=c.design(mono,bank,analog,info,arm,direct)
            base,y=c.design(mono[:,::-1],bank,dict(analog,history=analog['history'][:,::-1]),info,arm,direct)
            np.testing.assert_array_equal(base,start)
            np.testing.assert_array_equal(x,y)
            assert np.isfinite(x).all()
            if arm=='base_ensemble':
                ref,old=c.a.design(mono,bank,analog,'analog_direct' if direct else 'analog_tree')
                np.testing.assert_array_equal(start,ref)
                np.testing.assert_array_equal(x,old)


def test_duplicate_gate():
    p=np.array([[1.,2.,3.],[2.,4.,5.]])
    c.reject_copy(p)
    for bad in (p[:,[0,1,1]],np.c_[p,p[:,:2].mean(1)]):
        with pytest.raises(ValueError):
            c.reject_copy(bad)
