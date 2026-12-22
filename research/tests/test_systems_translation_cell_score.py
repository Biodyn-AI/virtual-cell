"""Audit disclosure boundaries and exact reuse of chromosome errors."""
import numpy as np
import pytest
from scripts import systems_translation_cell_score as sc
from vhcell.systems_field import build_field, losses


@pytest.mark.parametrize('kind,n,total,rivals',[('rna',268,133057,132165),
                                            ('protein',337,201850,200751)])
def test_comparison_membership(kind,n,total,rivals):
    earlier = [f'legacy{i}' for i in range(87)]
    earlier[0] = 'zero'
    earlier[84] = '661.coupled'
    labels = earlier+[f'conditional{i}' for i in range(n-87)]+sc.added()
    names,spec = build_field(labels)
    groups = sc.contests(labels,spec,kind)
    assert len(names)==total
    assert list(groups)==['731.coupled','726.coupled']
    assert len(groups['731.coupled']['direct'])==15251
    assert len(groups['731.coupled']['direct_single'])==101
    for model,z in groups.items():
        assert len(z['field'])==rivals
        assert len(z['historical'])==n+3*n*(n-1)//2
        assert len(z['previous_direct'])==11310
        assert len(z['own_pairs'])==3*(len(labels)-1)
        assert not set(z['field'])&set(z['own_pairs'])
        assert all(model not in names[i] for i in z['field'])
    direct = [names[i] for i in groups['731.coupled']['direct']]
    assert '661.coupled' in direct and '731.tenth' in direct
    assert not any('726.' in k or 'conditional' in k for k in direct)
    earlier = [names[i] for i in groups['726.coupled']['original']]
    assert not any('731.' in k or '726.coupled' in k for k in earlier)
    assert 'conditional2' in earlier and '726.tenth' in earlier
    assert len(earlier)==n+14+3*(n+14)*(n+13)//2
    with pytest.raises(ValueError):
        sc.contests(labels[:-1],spec,kind)


def test_reuse_identical_to_full_with_missing_values():
    rng = np.random.default_rng(732)
    labels = list('abcdefghi')
    roster = list('ABC')
    y = rng.normal(size=(11,4))
    y[0,2] = y[4,3] = y[10,0] = np.nan
    p = rng.normal(size=(9,11,4))
    c = np.array(list('BCBCABABACB'))
    old,s = build_field(labels[:5])
    names,t = build_field(labels)
    ref,count = losses(y,p,c,roster,s)
    slots = sc.mapping(names,old)
    assert len(slots)==len(old)
    np.testing.assert_array_equal(np.array(names)[slots],old)
    want,n = losses(y,p,c,roster,t)
    restored = sc.extend(y,p,c,roster,t,slots,5,ref,count)
    np.testing.assert_array_equal(restored,want)
    np.testing.assert_array_equal(n,count)
    with pytest.raises(AssertionError):
        sc.extend(y,p,c,roster,t,slots,5,ref,count+1)
    ref[0,1] += .02
    with pytest.raises(AssertionError):
        sc.extend(y,p,c,roster,t,slots,5,ref,count)
    with pytest.raises(ValueError):
        sc.mapping(names,old+['missing'])


def test_numerical_controls_never_scored():
    labels = sc.added()
    assert len(labels)==30 and len(set(labels))==30
    assert not any('half_step' in k or 'zero' in k for k in labels)
    assert labels[0]=='731.coupled' and labels[15]=='726.coupled'


def test_repeat_groups():
    def report(key,model='731.coupled',gain=.2):
        return {model:[dict(comparison=key,gain=gain)]}
    for key in ('direct','field','new'):
        assert sc.repeat(report(key))
        assert not sc.repeat(report(key,gain=-.1))
    assert sc.repeat(report('original','726.coupled'))
    assert not sc.repeat(report('zero'))
