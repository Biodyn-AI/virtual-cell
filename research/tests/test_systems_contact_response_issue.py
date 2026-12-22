"""Check the exact provenance of inner predictions and the final four-way join."""
import numpy as np
import pytest

from scripts import systems_contact_response as s
from vhcell import systems_contact_response as m


def test_pair_mask_and_missing_training_records():
    f=np.arange(20)%4
    y=np.arange(20*17,dtype=float).reshape(20,17)
    y[0,1]=np.nan
    y[f==1]=np.nan
    for key in ('1','12','13'):
        train,z=s.split(y,f,key)
        assert np.isnan(z[~train]).all()
        np.testing.assert_equal(y[train],z[train])
        assert set(f[train]).isdisjoint(map(int,key))
    for key in ('11','31','2','02','14'):
        with pytest.raises(ValueError):
            s.split(y,f,key)
    y[1,5]=2.
    with pytest.raises(ValueError):
        s.split(y,f,'13')


def test_every_inner_row_once_with_outer_exclusion():
    f=np.arange(48)%4
    for held in range(4):
        parts=[]
        for key in s.parents(held):
            assert str(held) in key
            ids=np.flatnonzero(np.isin(f,list(map(int,key))))
            p=np.broadcast_to(ids[None,:,None],(len(m.BASE),len(ids),17)).astype(float).copy()
            p[:,f[ids]==held]=-200
            parts.append((key,ids,p))
        oof=s.crossfit(f,held,parts)
        assert tuple(oof)==m.BASE
        for a in oof.values():
            np.testing.assert_equal(a[:,0],np.flatnonzero(f!=held))
        key,ids,p=parts[0]
        for invalid in [parts[1:],parts+parts[:1],[(key,ids[::-1],p),*parts[1:]]]:
            with pytest.raises(ValueError):
                s.crossfit(f,held,invalid)


def test_forecast_join_preserves_whole_chromosome_order():
    f=np.arange(28)%4
    rows=[]
    for k in range(4):
        ids=np.flatnonzero(f==k)
        z=np.broadcast_to(ids[None,:,None],(len(m.NAMES),len(ids),17)).astype(float)
        rows.append((ids,z))
    p=s.merge(f,rows)
    assert p.shape==(22,len(f),17)
    np.testing.assert_equal(p[4,:,15],np.arange(len(f)))
    for invalid in [rows[:-1],rows[::-1]]:
        with pytest.raises(ValueError):
            s.merge(f,invalid)


def test_static_axis_mismatch_and_unavailable_contact_guard():
    z=np.zeros((6,3),float)
    packet=dict(factors=['a','b','c'],paired=z,mask_paired=np.array([1,1,0,1,1,1],bool))
    np.testing.assert_equal(s.checked(packet,'paired'),z)
    z[2,0]=3.
    with pytest.raises(ValueError):
        s.checked(packet,'paired')
    z[2,0]=np.nan
    with pytest.raises(ValueError):
        s.checked(packet,'paired')


def test_all_clock_identity_and_labels():
    assert sum(map(len,s.CLOCKS.values()))==17
    labels="""distal distal_none distal_degree distal_shifted distal_rotated distal_inclusive
    distal_unshared distal_conventional distal_net distal_net_none distal_net_degree
    distal_net_shifted distal_net_rotated distal_net_inclusive distal_net_unshared
    distal_neighbors distal_neighbors_none distal_neighbors_shifted distal_ridge distal_boost
    distal_ridge_none distal_boost_none"""
    assert tuple(labels.split())==m.NAMES
    assert len(set(m.BASE))==15
