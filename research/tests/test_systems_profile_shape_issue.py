"""Check the exact provenance of inner predictions and the final four-way join."""
import numpy as np
import pytest

from scripts import systems_profile_shape as s
from vhcell import systems_profile_shape as m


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


def test_select_only_matching_base_predictions():
    axes = {'genes':np.asarray(list('abcdefgh')),'series':np.arange(17)}
    ids = np.array([3,5,7])
    def packet(names):
        return dict(**axes,ids=ids,names=np.array(names),
                    log2_change=np.broadcast_to(np.arange(len(names))[:,None,None],
                                                (len(names),len(ids),17)))
    basis = packet(s.old.model.NAMES)
    cis = packet(s.old.cis.model.NAMES)
    forecasts = s.select(basis,cis,axes,ids,'0')
    assert set(forecasts)==set(m.EARLIER)
    for k in m.EARLIER:
        names = s.old.model.NAMES if k in s.old.model.NAMES else s.old.cis.model.NAMES
        assert np.all(forecasts[k]==names.index(k))
    for other in (dict(ids=ids[::-1]),dict(names=basis['names'][::-1]),dict(series=np.arange(17)[::-1])):
        with pytest.raises(AssertionError):
            s.select({**basis,**other},cis,axes,ids,'0')
    with pytest.raises(AssertionError):
        s.select(basis,cis,axes,ids,'01')
    packets = packet(s.old.model.BASE),packet(s.old.cis.model.BASE)
    assert set(s.select(*packets,axes,ids,'02'))==set(m.EARLIER)
    assert set(s.PRIOR)==set(s.OUTER+s.PAIRS)
