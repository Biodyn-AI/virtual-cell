"""Study 743. Check the enlarged eligible set and required forecast alignment."""
import numpy as np
import pytest
from scripts import systems_decay_latent_score as sc


def test_rival_identity_and_eligibility():
    (names,spec),groups = sc.field()
    assert len(spec)==len(names)==2035
    compare = groups['742.latent']
    assert {k:len(v) for k,v in compare.items()}==dict(field=1926,single=36,
        historical=715,new=1211,controls=376,own_pairs=108)
    assert set(compare['field'])==set(compare['historical'])|set(compare['new'])
    assert all(('742.latent' in names[i])==(k=='own_pairs') for k,v in compare.items() for i in v)
    control = [names[i] for i in compare['controls']]
    assert '742.raw_tree' in control and 'unrestricted' in control and 'routes' not in control
    assert '742.mean_latent' not in control and '742.direct_pair' in control
    assert all('742.' not in names[i] for i in compare['historical'])
    assert sc.repeat([dict(comparison='new',gain=1.)])
    assert not sc.repeat([dict(comparison='742.direct_tree',gain=1.)])


def test_reselection_by_chromosome():
    rng = np.random.default_rng(42)
    n = 20
    chrom = np.repeat(['1','2','X','8'],5)
    y,p = rng.normal(size=n),rng.normal(size=(37,n))
    field,groups = sc.field()
    values,counts,roster = sc.aggregate(y,p,chrom,field)
    entries = sc.compare(values,counts,field[0],37,groups,100,741)['742.latent']
    required = (set(sc.NAMES)-{'742.latent'})|set(sc.GROUPS)
    extras = {r['winner'] for r in entries if r['comparison'] in sc.GROUPS}
    assert {r['comparison'] for r in entries}==required|extras
    curves = np.stack([w*p[i]+(1-w)*p[j] for i,j,w in field[1]])
    losses = abs(curves-y)
    for key,ids in groups['742.latent'].items():
        row = next(r for r in entries if r['comparison']==key)
        def margin(mask):
            e = losses[:,mask].mean(1)
            return min(e[ids])-e[22]
        np.testing.assert_allclose(row['omissions'],[margin(chrom!=c) for c in roster],atol=1.e-14)
        assert row['gain']==pytest.approx(margin(np.ones(n,bool)))


def test_wrong_roster_cannot_reach_assessment(monkeypatch,tmp_path):
    def prediction(source,*args):
        keys = np.arange(20)
        if 'latent' in str(source):
            keys = keys[::-1]
        return np.ones((22,20,4)),dict(genes=keys,chromosome=keys,valid=keys<18,fold=keys%4)
    monkeypatch.setattr(sc,'packet',prediction)
    monkeypatch.setattr(sc,'inventory',lambda *args:pytest.fail('opened outcomes'))
    with pytest.raises(AssertionError):
        sc.programs(tmp_path,'abc')
