"""Cross-check each site's latest candidate and the identity of its benchmarks."""
from collections import Counter
import pytest
from scripts import systems_changes1036 as changes


@pytest.fixture(scope='module')
def rows():
    return changes.collect()


def test_panel_and_metric_coverage(rows):
    assert Counter(r['reference'] for r in rows)==dict(previous=13,history=13,full=13,public=8,matched=13)
    assert Counter(r['study'] for r in rows if r['reference']=='full')=={1031:6,1032:3,1033:2,1036:2}
    assert [r['level'] for r in rows if r['task']=='Division' and r['reference']=='matched']==[.99375]*2
    for r in rows:
        if r['reference']=='previous':
            assert r['winner']=={'Citrate':'simplex1029','Growth':'bridge1026',
                                 'Protein':'recalibration1025','Division':'horizons_joint'}[r['task']]


def test_benchmarks_use_the_intended_information(rows):
    current = {(r['panel'],r['reference']):r for r in rows}
    for r in changes.latest():
        if r['comparison']==changes.MATCHED[r['task']]:
            entry = current[r['panel'],'matched']
            assert entry['winner']==r['winner'] and entry['loss']==r['nominee_error']
            assert [entry['lower'],entry['upper']]==[r['lower_gain'],r['upper_gain']]
    page = changes.render(rows)
    assert page.count('data-task=')==13 and 'systems_changes1036.csv' in page
    assert 'systems_round1031_results.md' in page and 'matched inputs' in page
    assert '1011–1015' not in page and page.count('No public comparison')==5


def test_reject_stale_previous_class_and_missing_panels(rows):
    for bad in [rows[:-1],rows+rows[:1]]:
        with pytest.raises(ValueError):
            changes.check(bad)
    for field in ('loss','lower','level','metric','winner'):
        updated = [dict(r) for r in rows]
        row = next(r for r in updated if r['reference']=='previous')
        row[field] = 'unrelated' if field in ('metric','winner') else float('nan')
        with pytest.raises(ValueError):
            changes.check(updated)
