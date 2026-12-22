import pytest
from scripts import systems_changes1015 as m


def test_three_references_report_distinct_claims():
    rows = m.collect()
    assert len(rows)==40
    assert sum(r['reference']=='public' for r in rows)==10
    assert {r['task'] for r in rows if r['reference']=='public'}=={'Division','Protein'}
    groups = {(r['study'],r['panel']) for r in rows}
    assert len(groups)==15
    for study,panel in groups:
        cell = [r for r in rows if (r['study'],r['panel'])==(study,panel)]
        assert {r['reference'] for r in cell}>={'previous','full'}
        assert max(r['loss'] for r in cell)-min(r['loss'] for r in cell)<1.e-12
    main = [r for r in rows if r['panel']=='Clemson20' and r['study']==1014]
    by_ref = {r['reference']:r for r in main}
    assert by_ref['public']['lower']>0
    assert by_ref['previous']['lower']<0<by_ref['previous']['upper']
    assert by_ref['previous']['pct']==pytest.approx(.05983335,abs=1.e-7)
    assert by_ref['full']['upper']<0
    assert by_ref['full']['level']==.99375


def test_loss_mismatch_on_any_reference_and_duplicates_rejected():
    rows = m.collect()
    for broken in [rows[:-1],rows+[rows[0]],[{**rows[0],'baseline':1.},*rows[1:]]]:
        with pytest.raises(ValueError):
            m.check(broken)


def test_one_page_offline_with_all_scheduled_rows():
    html = m.render(m.collect())
    assert html.count('data-task=')==15
    assert 'https://' not in html and '<script src' not in html
    assert 'systems_round1011.html' in html and 'systems_changes1015.csv' in html
    assert '99.375%' in html and '97.5%' in html
