"""Reconcile the concise progress table with prior nominees and field minima."""
from collections import Counter
import pytest

from scripts import systems_changes1028 as changes


def test_references_match_origins_and_compare_on_identical_panels():
    rows = changes.collect()
    assert len(rows)==47
    assert Counter(r['reference'] for r in rows)==dict(previous=13,history=13,full=13,public=8)
    prior = changes.previous()
    assert len(prior)==13
    assert {r['nominee'] for r in prior.values()}=={
        'reallocation1018','persistence1019','marginals1020','axes_joint'}
    for key,earlier in prior.items():
        cell = {r['reference']:r for r in rows if (r['task'],r['panel'])==key}
        assert set(cell)==({'previous','full','history','public'} if key[0] in ('Division','Protein')
                           else {'previous','full','history'})
        assert cell['previous']['winner']==earlier['nominee']
        assert cell['previous']['baseline']==pytest.approx(float(earlier['nominee_error']),abs=1.e-12)
        assert cell['history']['baseline']==pytest.approx(min(float(earlier['nominee_error']),
                                                    float(earlier['best_rival_error'])),abs=1.e-12)
        assert cell['full']['baseline']<=cell['history']['baseline']+1.e-12
        assert cell['full']['level']==(.99375 if key[0]=='Division' else .975)
        assert cell['history']['level']==.975


def test_invalid_or_inconsistent_results_are_rejected():
    rows = changes.collect()
    for broken in (rows[:-1],rows+[rows[0]],[{**rows[0],'baseline':1.},*rows[1:]]):
        with pytest.raises(ValueError):
            changes.check(broken)


def test_one_offline_page_includes_all_four_references():
    page = changes.render(changes.collect())
    assert page.count('data-task=')==13
    assert 'https://' not in page and '<script src' not in page
    assert 'systems_round1025.html' in page and 'systems_changes1028.csv' in page
    assert 'prior field' in page and 'prior nominee' in page
    assert '99.375%' in page and '97.5%' in page
