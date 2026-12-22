"""Check the exact provenance of inner predictions and the final four-way join."""
import numpy as np
import pytest

from scripts import systems_response_basis as s
from vhcell import systems_response_basis as m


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
    assert p.shape==(len(m.NAMES),len(f),17)
    np.testing.assert_equal(p[4,:,15],np.arange(len(f)))
    for invalid in [rows[:-1],rows[::-1]]:
        with pytest.raises(ValueError):
            s.merge(f,invalid)


def test_earlier_predictions_only_for_exact_held_genes_and_base_methods():
    ids = np.array([3,5,7])
    axes = {'genes':np.asarray(list('abcdefgh')),'series':np.arange(17)}
    names = s.cis.model.NAMES
    earlier = dict(**axes,ids=ids,names=np.array(names),
                   log2_change=np.broadcast_to(np.arange(len(names))[:,None,None],
                                                (len(names),len(ids),17)))
    prediction = s.select(earlier,axes,ids,'0')
    assert tuple(prediction)==m.EARLIER
    for name,value in prediction.items():
        assert name in s.cis.model.BASE
        assert np.all(value==names.index(name))
    for other in (dict(ids=ids[::-1]),dict(names=earlier['names'][::-1]),dict(series=np.arange(17)[::-1])):
        with pytest.raises(AssertionError):
            s.select({**earlier,**other},axes,ids,'0')
    with pytest.raises(AssertionError):
        s.select(earlier,axes,ids,'01')


def test_profile_identity_and_missing_values():
    p = {}
    for key,n in (('cell',155),('tissue',51)):
        p[key] = np.full((2,n),np.nan)
        p[key][0] = 0.
        p[key+'_names'] = np.arange(n).astype(str)
    cell,tissue = s.profiles(p,2)
    assert np.isnan(cell[1]).all() and (tissue[0]==0).all()
    for other in (dict(tissue=p['cell']),dict(cell_names=np.repeat('x',155)),
                  dict(cell=np.full_like(cell,-1.)),dict(tissue=np.full_like(tissue,np.inf))):
        with pytest.raises(ValueError):
            s.profiles({**p,**other},2)


def test_all_clock_identity_and_labels():
    assert sum(map(len,s.CLOCKS.values()))==17
    assert len(set(m.NAMES))==21 and len(set(m.BASE))==17
    assert m.NAMES[0]=='basis'
    assert all(v in s.cis.model.BASE for v in m.EARLIER)
    assert set(s.PRIOR)==set(s.PAIRS+s.OUTER)
