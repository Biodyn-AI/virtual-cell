"""1008. Compare co-absence frequencies to explicit omitted-column matches."""
import numpy as np
import pandas as pd
import pytest
from scripts import systems_growth_absence_support as support


def direct(mask,fold,q,j):
    missing,distance = [],[]
    first = np.delete(mask[q],j)
    for k,row in enumerate(mask):
        if fold[k]==fold[q]:
            continue
        other = np.delete(row,j)
        missing.append(not row[j])
        distance.append([abs(int(other.sum())-int(first.sum())),(first!=other).sum(),
                         (np.roll(first,1)!=other).sum()])
    output = []
    for d in np.asarray(distance).T:
        w = np.exp(-d/3.)*(d<=12)
        output.append([(1.+sum(w*missing))/(2.+sum(w)),sum(w>0),
                        sum(w)**2/sum(w*w) if sum(w) else 0.,
                        sum(w*d)/sum(w) if sum(w) else 0.])
    return output


def test_neighbors_exclude_line_and_related_plates():
    rng = np.random.default_rng(128)
    mask = rng.random((105,60))>.13
    mask[0] = False
    fold = np.arange(len(mask))%4
    q,line = np.where(~mask)
    ans = support.match(mask,fold,q,line)
    for i in [0,63,64,126,180,-1]:
        np.testing.assert_allclose(ans[i],direct(mask,fold,q[i],line[i]),atol=1.e-11)
    assert np.all(ans[0,:,1:]==0)
    # Changing a peer's target bit alone changes the label, never its distance.
    mask = np.ones((4,60),bool)
    mask[0,3] = False
    probe = lambda: support.match(mask,np.arange(4),np.array([0]),np.array([3]))[0]
    a = probe()
    mask[1,3] = False
    b = probe()
    np.testing.assert_allclose(a[:,1:],b[:,1:])
    assert np.all(b[:,0]>a[:,0])
    with pytest.raises(AssertionError):
        support.match(mask,np.arange(4),np.array([0]),np.array([4]))


def test_guard():
    n = np.array([53,54,55,56])
    weight = np.zeros((4,3,4))
    weight[:,1,1] = [32,32,31,40]
    weight[:,1,2] = [16,16,20,15.9]
    np.testing.assert_array_equal(support.usable(n,weight),[False,True,False,False])


def test_support_veto():
    groups = np.tile(np.arange(20),2)
    rows = pd.DataFrame(dict(pair=groups,line=groups%5,plate=groups%5,experiment='A'))
    high = np.repeat([False,True],20)
    n = np.full(40,54)
    a = np.zeros((40,3,4))
    a[:,1,:] = [.15,32,20.,0.]
    assert support.review(rows,n,a,high,'development')['pass']
    rows.loc[0,'pair'] = 1
    assert not support.review(rows,n,a,high,'development')['pass']
    a[:8,1,1] = 4
    assert support.review(rows,n,a,high,'held')['pass']
    a[8,1,1] = 3
    assert not support.review(rows,n,a,high,'held')['pass']
    a[:,1,:] = [.001,32,20.,0.]
    assert not support.review(rows,n,a,high,'held')['pass']


def test_unseen_dose_of_known_pair_has_no_support():
    # The pair has a historical fold. The exact dose group does not.
    frame = pd.DataFrame(dict(pair=np.r_[np.repeat(np.arange(6),10),0],plate=np.r_[np.repeat(np.arange(6),10),6],
                              experiment='A',first='7',second='9',dose_a=0.,dose_b=1.,
                              line=np.r_[np.arange(60),59]))
    frame.loc[60,'dose_a'] = 2.
    counts,weights = support.prepare(frame,60)
    np.testing.assert_array_equal(counts,[0])
    np.testing.assert_array_equal(weights,0.)
