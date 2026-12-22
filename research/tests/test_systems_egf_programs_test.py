import numpy as np
import pytest

from scripts import systems_egf_programs_test as sc


def test_field_extends_all_historical_mixtures_and_is_exhaustive():
    prefix = [str(i) for i in range(102)]+sc.local.NEW+sc.old.distal.NEW+sc.old.NEW
    labels,spec,g = sc.field(prefix+sc.NEW)
    assert len(spec)==len(labels)==53487
    assert len(g['field'])==52922 and len(g['own_pairs'])==564
    assert set(g['unrestricted'])==set(g['field'])|set(g['own_pairs'])
    assert set(g['field'])==set(g['historical'])|set(g['new'])
    assert [labels[i] for i in g['historical']]==sc.old.field(prefix)[0]
    assert len(g['controls'])==1080 and len(g['earlier_controls'])==715
    assert len(g['program_only'])==210
    assert set(g['earlier_controls'])<set(g['controls'])
    assert set(g['program_only'])<set(g['new'])
    with pytest.raises(ValueError):
        sc.field(prefix+sc.NEW[::-1])


def test_reuse_matches_full_naive_enumeration():
    rng = np.random.default_rng(42)
    y = rng.normal(size=(8,4))
    y[0,2:] = np.nan
    pred = rng.normal(size=(5,8,4))
    chrom = np.array(list('12133441'))
    parts = [np.arange(2),np.arange(2,4)]
    keep = np.ones(8,bool)
    _,spec = sc.build_field(list('abcde'))
    ids = np.array([j for j,(a,b,_) in enumerate(spec) if max(a,b)<3])
    previous = sc.local.sums(y,pred,chrom,keep,parts,[spec[j] for j in ids])
    expected = sc.local.sums(y,pred,chrom,keep,parts,spec)
    observed = sc.extend(y,pred,chrom,parts,spec,ids,previous,3)
    for a,b in zip(expected,observed,strict=True):
        np.testing.assert_array_equal(a,b)
    previous[0][0,0,1] += .2
    with pytest.raises(AssertionError):
        sc.extend(y,pred,chrom,parts,spec,ids,previous,3)


def test_select_rivals_again_after_each_omission():
    k = len(sc.NEW)
    v = np.full((1,3,k),9.)
    v[0,:,0] = 3.
    v[0,:,1] = [1.,4.,5.]
    v[0,:,2] = [9.,1.,1.]
    rows = sc.contrasts(v,np.ones((1,3)),sc.NEW,sc.NEW,{'field':np.arange(1,k)},300)
    row = next(r for r in rows if r['comparison']=='field')
    np.testing.assert_allclose(row['omissions'],[-2.,0.,-.5])
    assert len([r for r in rows if r['model']=='856.regulated'])==12


def test_advance_schedule_only_for_preregistered_point_gains():
    for key in ('field','program_only','new','controls','single','unrestricted'):
        assert sc.repeat([dict(model=sc.NOMINEE,comparison=key,gain=.01)])==(key in ('field','program_only'))
        assert not sc.repeat([dict(model=sc.NOMINEE,comparison=key,gain=0.)])
