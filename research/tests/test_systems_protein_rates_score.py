"""Small brute-force checks for the one-program historical comparison."""
import numpy as np
import pytest

from scripts import systems_protein_rates_score as score
from vhcell.systems_comparison import compare
from vhcell.systems_field import build_field, evaluate, losses


def sample():
    labels=['zero','old','rna_0010','translation','625.full','rates_constant_minus_0010',
            'rates_mean_only','rates_offset','rates_rna_offset_0010','rates_mass_rna_0010',
            'rates_rna_mass_0010','rates_complex','rates']
    history=set(labels[:4])
    direct={'zero','old','625.full'}
    return labels,history,direct


def test_roster_families_partition_rivals_and_shifts():
    labels,history,direct=sample()
    names,spec=build_field(labels)
    groups=score.groups(labels,spec,history,direct)
    def members(key):
        return {names[i] for i in groups[key]}
    assert set(names)-{'rates'}==members('field')|members('own_pairs')
    assert members('field').isdisjoint(members('own_pairs'))
    assert members('direct')==set(build_field(['zero','old','625.full'])[0])
    assert len(members('linear'))==1
    assert len(members('centered'))==2
    assert len(members('shift_linear'))==3
    assert len(members('offset_linear'))==15
    assert len(members('no_gene'))==5+30
    assert members('shift_linear')<members('offset_linear')<members('simple')
    assert 'translation' in members('original')
    assert not any('translation' in name for name in members('historical'))
    assert not any('625.' in name or 'old' in name for name in members('conditional'))
    assert 'rates_mean_only' in members('no_gene') and 'rates_mass_rna_0010' not in members('no_gene')
    assert members('new')==set(build_field(labels[5:-1])[0])


def test_reselection_omissions_and_intervals_agree_with_dense_scores():
    labels,history,direct=sample()
    names,spec=build_field(labels)
    groups=score.groups(labels,spec,history,direct)
    rng=np.random.default_rng(907)
    y=rng.normal(size=(11,1))
    p=rng.normal(size=(len(labels),11,1))
    c=np.array(['X']*4+['Y']*5+['1']*2)
    sums,counts=losses(y,p,c,sorted(set(c)),spec)
    draws=75
    observed=list(score.assess(sums,counts,names,groups,draws,chunk=13))
    check=evaluate(sums[None],counts[None],names,spec,['rates'],draws,639)
    extra={k:[names[i] for i in ids] for k,ids in groups.items() if k not in ('field','own_pairs')}
    check+=compare(sums[None],counts[None],names,'rates',extra,draws,639)
    assert len(observed)==len(check)
    by_name={r['comparison']:r for r in observed}
    for expected in check:
        actual=by_name[expected['comparison']]
        for key,val in expected.items():
            if isinstance(val,str):
                assert actual[key]==val
            else:
                np.testing.assert_allclose(actual[key],val,atol=1.e-12,rtol=0.)


def test_removing_nominee_aliases_and_preserving_other_ties():
    x=np.arange(4,dtype=float)
    labels,values,aliases=score.tied({'A':x,'B':x,'C':-x,'rates':-x})
    assert aliases==['C'] and labels==['A','B','rates']
    np.testing.assert_array_equal(values[0],values[1])
    assert score.distinct(values,build_field(labels)[1])==5


def test_guard_rejects_non_protein_targets():
    guard=score.guard('/source/score_only/protein.npz')
    guard('open',('/source/score_only/protein.npz',))
    guard('open',('/source/issued/protein.npz',))
    for p in ['/source/score_only/GSE282654.npz','/foreign/score_only/protein.npz']:
        with pytest.raises(PermissionError):
            guard('open',(p,))
