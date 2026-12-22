"""Verify the latest per-task comparisons against each preceding study."""
import pytest
from scripts import systems_changes1030 as changes


def test_latest_panels_are_counted_once():
    rows = changes.collect()
    assert len(rows)==47
    assert {r['study'] for r in rows}=={1025,1026,1029,1030}
    assert [sum(r['lower']>0 for r in rows if r['reference']==k)
            for k in ('previous','history','public','full')]==[2,0,8,0]
    wells = {r['reference']:r for r in rows if r['panel']=='Clemson20'}
    assert wells['previous']['winner']=='paths_joint'
    assert wells['full']['pct']==pytest.approx(-.3862,abs=.0001)
    assert wells['full']['level']==.99375
    assert wells['history']['pct']>0>wells['history']['lower']
    assert wells['history']['baseline']>wells['full']['baseline']
    page = changes.render(rows)
    assert page.count('data-task=')==13
    assert '1028 ·' not in page and '1027 ·' not in page
    assert '1030 ·' in page and '1029 ·' in page
    assert 'systems_changes1030.csv' in page and 'systems_round1025_results.md' in page


def test_invalid_followup_is_rejected():
    rows = changes.collect()
    for broken in (rows[1:],rows+[rows[-1]]):
        with pytest.raises(ValueError):
            changes.check(broken)
    for field in ('loss','baseline','lower'):
        wrong = [dict(r) for r in rows]
        wrong[-1][field] = float('nan')
        with pytest.raises(ValueError):
            changes.check(wrong)

