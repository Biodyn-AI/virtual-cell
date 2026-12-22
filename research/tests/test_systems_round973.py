"""Cross-check the report against signed panel definitions and selected source values."""
from collections import Counter
import csv
import hashlib
import io
import json

import pytest

from scripts import systems_round973 as report


@pytest.fixture(scope="module")
def rows():
    return list(report.comparisons())


def test_complete(rows):
    # All earlier controls, role labels, draw schedules and original precision survive verbatim.
    prior = [r for r in rows if r['study'] not in (979,981)]
    assert hashlib.sha256(report.table(prior).encode()).hexdigest()==(
        '245f6078ea4c93379c5d4267fc00636a6fd0362358d3381999f50ba273432030')
    assert Counter(str(r['study']) for r in prior) == {
        '973':432, '974':1392, '974L':1600, '975':152, '976':2058, '978':2142}
    assert len({tuple(r[k] for k in ('study','panel','scope','comparison','schedule','draws'))
                for r in rows}) == len(rows)
    main = [r for r in prior if r['view']=='Full field']
    assert len(main)==15 and all(r['gain']<0 for r in main)
    assert all(r['panel_role']=='primary' and r['schedule_role']=='main' for r in main)
    public = [r for r in prior if r['view']=='Public benchmarks']
    assert len(public)==10 and all(r['lower_gain']>0 for r in public)
    assert all(r['panel_role']=='sensitivity' for r in rows if r['study']=='974L' or
               r['panel']=='Clemson10' or r['scope']=='resolved')


def test_uncertainty_and_controls(rows):
    for r in rows:
        assert r['lower95']<=r['upper95'] and r['lower99375']<=r['upper99375']
        k = '99375' if r['confidence']==.99375 else '975'
        assert (r['lower_gain'],r['upper_gain'])==(r['lower'+k],r['upper'+k])
    sri = {r['comparison']:r for r in rows if r['study']==974 and r['panel']=='SRI'
           and r['scope']=='date' and r['schedule_role']=='main'}
    assert sri['all']['gain']==pytest.approx(-.020577576097235095)
    assert sri['all']['upper_gain']<0<sri['matched']['upper_gain']
    assert sri['matched']['view']=='Comparable inputs' and sri['matched']['draws']==2048
    assert sri['controls']['view']=='Controls'
    assert any(r['comparison']=='previous/crossfit973/no_self' and
               r['nominee']=='crossfit973/no_self' for r in rows)
    assert {r['comparison'] for r in rows if r['panel']=='Michigan' and r['draws']==6435}=={'expanded','field'}
    assert all(r['confidence']==.99375 and r['resampling_unit']=='recording'
               for r in rows if r['task']=='Division' and r['comparison']=='full')


def test_portable_and_identical(rows):
    html = report.render(rows)
    assert 'https://' not in html and '../docs/systems_round973_results.md' in html
    assert 'systems_round973.csv' in html and 'DATA_ROWS' not in html
    keys, values = json.loads(html.split('const [keys,values]=')[1].split(';\n')[0])
    assert [keys,*values]==[list(rows[0]),*[list(r.values()) for r in rows]]
    assert list(csv.reader(io.StringIO(report.table(rows))))==[keys,*[list(map(str,v)) for v in values]]


def test_reject_modified_input(tmp_path):
    (tmp_path/'systems_division_memory_scores.json').write_text('{}')
    with pytest.raises(ValueError,match='digest'):
        report.source('division_memory_scores.json',tmp_path)


def test_growth_groups_and_nonempty_views(rows):
    assert all(r['view'] for r in rows)
    checks = [r for r in rows if r['study']=='974L' and r['panel']=='Pittsburgh' and r['scope']=='single']
    assert {r['draws'] for r in checks} == {2034,32493}
    assert all(r['kind']=='Earlier comparable inputs' for r in checks if r['comparison']=='974_matched')
    assert all(r['kind']=='Controls' for r in checks if r['comparison']=='coverage')


def test_trust_cell(rows):
    trust = [r for r in rows if r['study']==981]
    assert len(trust)==369*6
    assert {r['nominee'] for r in trust}=={'trust_cell'}
    assert {r['comparison'] for r in trust if r['view']=='Previous field'}=={'history978'}
    assert len([r for r in trust if r['view']=='Controls'])==2*(10+1)
    main = {r['panel']:r for r in trust if r['view']=='Full field'}
    assert set(main)=={'Granada','Clemson20'}
    assert main['Granada']['gain']==pytest.approx(-3.1487376635468654e-05)
    assert main['Clemson20']['upper_gain']==pytest.approx(-8.399498970027008e-05)
    public = [r for r in trust if r['view']=='Public benchmarks']
    assert len(public)==2 and all(r['lower_gain']>0 for r in public)
    assert '8.70–17.10%' in report.render(rows)


def test_coverage979(rows):
    coverage = [r for r in rows if r['study']==979]
    assert len(coverage)==8*(40+2*93)
    assert {r['nominee'] for r in coverage}=={'coverage979'}
    assert {r['panel'] for r in coverage if r['view']=='Full field'}=={'SRI','Pittsburgh'}
    assert {r['comparison'] for r in coverage if r['view']=='Comparable inputs'}=={'matched','new_matched'}
    assert {r['comparison'] for r in coverage if r['view']=='Controls'}=={
        'controls','coverage','low979','high979','reverse979','linear979','smooth979',
        'linked979','uncorrected979','no_ordered979'}
    assert all((r['scope']=='date')==(r['panel_role']=='primary') for r in coverage)
    assert len([r for r in rows if r['view']=='Full field'])==19
    assert len([r for r in rows if r['view']=='Public benchmarks'])==12
    html = report.render(rows)
    assert 'of 19</b>' in html and '<select id="study">' in html


def test_interval_interpretation(rows):
    primary = [r for r in rows if r['view']=='Full field']
    html = report.render(rows)
    assert f"{sum(r['upper_gain']<0 for r in primary)} of 19" in html
    assert 'reselection can shift' in html
    # Resampled leaders move. The Michigan interval need not enclose the original estimate.
    michigan, = [r for r in primary if r['panel']=='Michigan']
    assert michigan['gain']>michigan['upper_gain']


def test_pittsburgh_comparison_changes(rows):
    primary = [r for r in rows if r['view']=='Full field']
    inconclusive, = [r for r in primary if r['upper_gain']>=0]
    assert (inconclusive['study'],inconclusive['panel'])==(979,'Pittsburgh')
    earlier, = [r for r in rows if r['view']=='Previous field' and r['study']==979
                and r['panel']=='Pittsburgh']
    assert earlier['lower_gain']<inconclusive['gain']<0<earlier['gain']<earlier['upper_gain']
    assert earlier['gain_percent']==pytest.approx(1.396282)
    assert 'Pittsburgh in study 979' in report.render(rows)
