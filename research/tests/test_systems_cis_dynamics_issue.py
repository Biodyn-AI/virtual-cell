"""Study 747. Verify the calendar, fold partition and inner prediction isolation."""
import numpy as np
import pytest
from scripts import systems_cis_dynamics as issue
from vhcell import systems_cis_dynamics as model


def test_asymmetric_fallback_and_unavailable_channels():
    n = 6
    m = dict(basal=np.arange(n*3).reshape(n,3),delay_min=np.r_[np.nan,np.ones(n-1)*11.],
             span_bp=np.ones(n)*20)
    a = dict(features=np.ones((n,16)))
    c = {k:np.ones((n,7)) for k in ('overlap_bp','core_bp','upstream_bp','peak_count','max_signal')}
    f = np.eye(n,dtype=float)
    b = dict(paired=f,upstream_paired=f,promoter=f,mask_paired=np.arange(n)>0,
             mask_upstream_paired=np.arange(n)>0,mask_promoter=np.arange(n)>0)
    for k in ('paired','upstream_paired','promoter'):
        b[k][0] = 0.
    z = issue.design(m,c,dict(rna_half_min=np.r_[np.nan,np.ones(n-1)*25.]),a,b,
                     np.array(['a']),np.array([60]))
    assert z.half.tolist()==[240.]+5*[25.]
    assert z.processing.tolist()==[10.]+5*[11.]
    assert np.isfinite(z.general).all() and z.paired[0].sum()==0
    assert (z.paired[1:]==f[1:]).all()
    assert z.general[0].tolist()!=z.general[1].tolist()


def test_mask_rejects_any_real_held_label():
    fold = np.repeat(np.arange(4),4)
    t = np.ones((16,17))
    t[fold==0] = np.nan
    train,output = issue.split(t,fold,(0,3))
    np.testing.assert_equal(train,np.isin(fold,[1,2]))
    np.testing.assert_equal(np.isnan(output).all(1),~train)
    t[0,16] = -1.e-6
    with pytest.raises(ValueError):
        issue.split(t,fold,(0,3))


def test_inner_and_final_reassembly():
    fold = np.repeat(np.arange(4),6)
    parts = []
    for k in [0,2,3]:
        ids = np.flatnonzero(np.isin(fold,[1,k]))
        values = np.broadcast_to(ids[None,:,None],(len(model.BASE),len(ids),17))
        parts.append(((1,k),ids,values))
    inside = issue.crossfit(fold,1,parts)
    np.testing.assert_equal(inside['coupled'][:,0],np.flatnonzero(fold!=1))
    with pytest.raises(ValueError):
        issue.crossfit(fold,1,parts[:2])
    with pytest.raises(ValueError):
        issue.crossfit(fold,1,parts+[parts[0]])
    with pytest.raises(ValueError):
        issue.crossfit(fold,1,[((0,2),*parts[0][1:]),*parts[1:]])
    joined = []
    for k in range(4):
        ids = np.flatnonzero(fold==k)
        values = np.broadcast_to(ids[None,:,None],(len(model.NAMES),len(ids),17))
        joined.append((ids,values))
    np.testing.assert_equal(issue.merge(fold,joined)[3,:,1],np.arange(len(fold)))
    with pytest.raises(ValueError):
        issue.merge(fold,joined[::-1])


def test_exclusion_combinations():
    assert issue.parents(2)==['02','12','23']
    for k in ('01','02','03','12','13','23'):
        assert sum(k in issue.parents(j) for j in range(4))==2
    assert len(set(model.NAMES))==len(model.NAMES)
    assert 'cis' in model.NAMES
