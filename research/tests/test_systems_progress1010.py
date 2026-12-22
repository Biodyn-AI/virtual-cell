import pytest
from scripts import systems_progress1010 as m


def test_retain_all_primary_panels_and_nominees():
    rows = m.records()
    assert len(rows)==88
    assert {r['task'] for r in rows}==set(m.ROSTER)
    assert len({(r['task'],r['panel']) for r in rows})==13
    assert all(r['view']=='Full field' for r in rows)
    assert not any(r['study']==1006 for r in rows)


def test_progress_tracks_the_best_observation_separately_from_the_nominee():
    rows = m.records()
    history = [r for r in rows if r['panel']=='Michigan']
    first = history[0]
    assert first['progress']==0.
    updated = next(r for r in history if r['study']==1004)
    assert updated['progress']==pytest.approx(2.60363,abs=.00001)
    assert updated['gain_percent']==pytest.approx(-7.6688,abs=.0001)
    assert 'rotated' in updated['winner']
    assert updated['upper_gain']<0


def test_duplicate_or_missing_panel_and_inconsistent_metric_fail_closed():
    records = m.records()
    for broken in (records[:-1],records+[records[0]],[{**records[0],'scope':'other'},*records[1:]],
                   [{**records[0],'gain':1.},*records[1:]]):
        with pytest.raises(ValueError):
            m.check(broken)


def test_report_has_only_local_content():
    doc = m.render(m.records())
    assert '<script src' not in doc and 'https://' not in doc
    assert all(f'systems_round{tag}.html' in doc for tag in m.PINS)
    assert 'systems_round1003_results.md' in doc
