import numpy as np
import pytest
from scripts import systems_egf_program_transfer_test as check


def test_two_frozen_comparisons_contain_all_eligible_methods():
    names,spec,groups = check.fields()
    assert len(set(names))==len(spec)==4845
    for model,g in groups.items():
        assert len(g['field'])==4676 and len(g['historical'])==1926 and len(g['single'])==56
        assert {names[k] for k in g['single']}==set(check.SINGLES)-{model}
        assert all(check.SINGLES.index(model) not in spec[i][:2] for i in g['field'])
        assert len(g['controls'])==782
        assert set(g['unrestricted'])==set(g['field'])|set(g['own_pairs'])
        assert set(g['matched'])<=set(g['same_sources'])<=set(g['field'])
    assert len(groups['869.integrated']['matched'])==287
    assert len(groups['871.ontology']['matched'])==35
    assert len(groups['871.ontology']['same_sources'])==2501
    assert all(not names[j].startswith('869.') for i in groups['871.ontology']['same_sources'] for j in spec[i][:2])


def test_decision_is_conjunctive_across_schedules_and_programs():
    rows = [dict(endpoint=k,draws=n,gain=.1,lower_97_5=.04,lower_98_75=.001,
                 upper_97_5=.2,omission_min=.00001) for k in check.old.PANELS for n in check.old.DRAWS]
    assert check.passes(rows,'98_75')
    rows[-1]['lower_98_75'] = -.0001
    assert check.passes(rows,'97_5') and not check.passes(rows,'98_75')
    rows[0]['upper_97_5'] = -.0001
    assert not check.passes(rows,'97_5')
    rows[0]['upper_97_5'] = .3
    rows[4]['omission_min'] = -.01
    assert not check.passes(rows,'97_5')
    with pytest.raises(ValueError):
        check.passes(rows[1:],'97_5')


def test_simultaneous_scores_replay_even_when_other_nominee_wins():
    names,spec,one = check.earlier.field(['a','b','c','d'],'c',['a','b'],2)
    two = check.earlier.field(['a','b','c','d'],'d',['a','b'],2)[2]
    rng = np.random.default_rng(42)
    v,n = rng.uniform(.1,.8,(2,6,len(spec))),np.ones((2,6))
    v[:,:,3] *= .1
    rows = check.compare(v,n,names,4,{'c':one,'d':two},128,637)
    for k,g in [('c',one),('d',two)]:
        check.earlier.audit(v,n,names,rows[k],g,128)
    assert next(r['winner'] for r in rows['c'] if r['comparison']=='field')=='d'
