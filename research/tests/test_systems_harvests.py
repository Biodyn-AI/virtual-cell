"""Small literal probe-level oracle and guarded eligibility cases for study 718."""
import itertools
from statistics import median

import numpy as np
import pytest

from scripts import systems_harvests as harvests


def literal(x, selected):
    def linear(probe,t,ids):
        return sum(float(probe[t,k]) for k in ids)/len(ids)

    def changes(t,stim,control):
        return [np.log2(linear(p,t,stim)/linear(p,0,control)) for p in x]

    out = {'baseline':median(np.log2(linear(p,0,selected)) for p in x),
           'log2fc':[],'mad':[]}
    m = len(selected)
    if m>1:
        out['variance'] = []
    for t in range(7):
        z = changes(t,selected,selected)
        mid = median(z)
        out['log2fc'].append(mid)
        out['mad'].append(median(abs(value-mid) for value in z))
        if m>1:
            var = 0.
            for control in [False,True]:
                omissions = []
                for sub in itertools.combinations(selected,m-1):
                    a,b = (selected,sub) if control else (sub,selected)
                    omissions.append(median(changes(t,a,b)))
                var += (m-1.)/m*sum((v-sum(omissions)/m)**2 for v in omissions)
            out['variance'].append(var if t else 0.)
    return out


@pytest.mark.parametrize('width',[2,5,8])
def test_literal_arithmetic_means_medians_and_both_jackknives(width):
    raw = 9.+np.random.default_rng(width).lognormal(4.,1.4,(2,width,7,3))
    for ids in ((0,1,2),(1,2),(0,2),(0,1),(0,),(1,),(2,)):
        checked = harvests.summary(raw,ids)
        for i,probes in enumerate(raw):
            expected = literal(probes,ids)
            assert set(checked)==set(expected)
            for key,ref in expected.items():
                np.testing.assert_allclose(checked[key][i],ref,rtol=0.,atol=1.e-12)
                if key!='baseline':
                    assert checked[key][i,0]==0.


def test_pair_variance_separate_reference_and_clock_contributions():
    raw = np.full((1,4,7,3),32.)
    raw[:,:,1,0] *= 4.
    raw[:,:,0,0] *= 2.
    result = harvests.summary(raw,(0,1))
    np.testing.assert_allclose(result['variance'][0],[0.,1.25,.25,.25,.25,.25,.25])
    np.testing.assert_allclose(result['log2fc'][0,1],np.log2(5./3.))
    assert result['baseline'][0]==np.log2(48.)


def probes():
    index = np.repeat([0,1,2,3], [9,7,5,3])
    channel = np.array([0]*4+[1]*5+[0]*3+[1]*4+[1]*8)
    f = np.array([.7]*4+[.2,.3,.5,.75,.9]+[.4]*3+[.2,.6,.7,.8]+[.4]*5+[.9]*3)
    x = 10.+np.random.default_rng(718).random((len(index),7,3))*100.
    return dict(gene_index=index,channel=channel,fraction=f,intensity=x)


def test_counts_minimum_probes_and_half_boundary():
    rows = probes()
    out,checks = harvests.aggregate(rows,5,verify=True)
    mask = np.array([[1,0,0,0,0],[1,1,1,0,0],[1,0,1,0,0],[1,1,0,0,0]],bool)
    np.testing.assert_array_equal(out['retained'],[[4,3,0,0,0],[5,4,5,3,0],[2,1,5,0,0],[3,3,0,3,0]])
    assert checks==3*mask.sum()
    for key,v in out.items():
        if key=='retained':
            continue
        shape = (4,5) if key.endswith('baseline') else (4,5,7)
        expected = mask if len(shape)==2 else np.repeat(mask[...,None],7,axis=2)
        if '_' in key:
            expected = np.stack([expected]*3)
        assert v.dtype==np.float64 and not np.isinf(v).any()
        np.testing.assert_array_equal(np.isfinite(v),expected)
    target = rows['intensity'][6:9]
    for f in range(3):
        for prefix,columns in [('pair',[k for k in range(3) if k!=f]),('single',[f])]:
            for key,value in literal(target,columns).items():
                np.testing.assert_allclose(out[prefix+'_'+key][f,3,0],value,atol=1.e-12)


def test_above_filter_held_changes_cannot_affect_pair_or_reciprocal_single():
    for f in range(3):
        rows = probes()
        orig,_ = harvests.aggregate(rows,5)
        rows['intensity'][:,:,f] += 1.e14*np.arange(1.,8.)
        revised,_ = harvests.aggregate(rows,5)
        for key in orig:
            if key.startswith('pair_'):
                assert orig[key][f].tobytes()==revised[key][f].tobytes()
            if key.startswith('single_'):
                for j in set(range(3))-{f}:
                    assert orig[key][j].tobytes()==revised[key][j].tobytes()
        assert not np.array_equal(orig['single_log2fc'][f,0,0],revised['single_log2fc'][f,0,0])


def test_ids_checked_before_selection_are_unique_and_accepted():
    original = probes()
    n = len(original['channel'])
    ids = np.arange(n)[::-1]
    bank = dict(original,pid=ids,accepted=np.ones(n,bool),present=np.ones(n,bool))
    subset = np.array([1,4,7])
    selected = harvests.strict_rows(bank,subset)
    for k in original:
        np.testing.assert_array_equal(selected[k],original[k][n-1-subset])
    for key in ('present','accepted'):
        flags = np.ones(n,bool)
        flags[n-2] = False
        with pytest.raises(ValueError):
            harvests.strict_rows({**bank,key:flags},subset)
    for subset in ([0,0],[1,24],[3,2]):
        with pytest.raises(ValueError):
            harvests.strict_rows(bank,np.array(subset))
    with pytest.raises(ValueError):
        harvests.strict_rows(dict(bank,pid=np.zeros(n,int)),np.array([0]))


@pytest.mark.parametrize('invalid',[8.,7.,np.nan,np.inf])
def test_invalid_fixed_membership_is_never_reaveraged(invalid):
    rows = probes()
    rows['intensity'][0,0,2] = invalid
    with pytest.raises(ValueError):
        harvests.aggregate(rows,5)


def test_channel_and_gene_metadata_validation():
    for name,value in [('channel',2),('fraction',np.nan),('fraction',1.1),('gene_index',5)]:
        rows = probes()
        rows[name][0] = value
        with pytest.raises(ValueError):
            harvests.aggregate(rows,5)


def test_wide_map_preserves_exact_acceptance_including_absent_probes():
    rows = probes()
    signal = rows['intensity']
    n = len(signal)
    signal[2]=np.nan
    signal[9,4,0]=8.
    present = np.arange(n)!=2
    accepted = present&(np.arange(n)!=9)
    bank = dict(rows,pid=np.arange(n),accepted=accepted,present=present)
    selected = harvests.wide_rows(bank)
    for k in rows:
        np.testing.assert_array_equal(selected[k],rows[k][accepted])
    with pytest.raises(ValueError):
        harvests.wide_rows({**bank,'accepted':present})
    with pytest.raises(ValueError):
        harvests.wide_rows({**bank,'present':accepted})


def test_valid_full_shape_and_stale_reference_guard():
    rows = probes()
    fields,_ = harvests.aggregate(rows,5)
    keys = ('retained','log2fc','mad','variance')
    archive = {k:fields[k].copy() for k in keys}
    assert max(harvests.agreement(fields,archive).values())==0.
    for key in keys:
        altered = archive[key].copy()
        altered.flat[1 if key!='retained' else 0]+=1
        with pytest.raises(ValueError):
            harvests.agreement(fields,{**archive,key:altered})
    altered = archive['mad'].copy()
    altered.flat[0]=np.nan
    with pytest.raises(ValueError):
        harvests.agreement(fields,{**archive,'mad':altered})
