"""Validate the historical score transcription, cohort roles and portable report."""
from collections import Counter
import csv
import io
import json

import pytest

from scripts import systems_round991 as report


@pytest.fixture(scope="module")
def rows():
    return list(report.comparisons())


def test_complete(rows):
    counts = Counter(r['study'] for r in rows)
    assert counts=={991:672,992:2496,993:170,994:2454,995:2526,996:2598}
    assert len({tuple(r[k] for k in ('study','panel','scope','comparison','schedule','draws'))
                for r in rows})==len(rows)
    primary = [r for r in rows if r['view']=='Full field']
    assert len(primary)==17 and all(r['panel_role']=='primary' and r['schedule_role']=='main' for r in primary)
    assert all(r['upper_gain']<0 for r in primary)
    comparable = [r for r in rows if r['view']=='Comparable inputs']
    assert len(comparable)==10
    assert sum(r['upper_gain']<0 for r in comparable)==7 and all(r['gain_percent']<0 for r in comparable)


def test_transcription(rows):
    for r in rows:
        k = '99375' if r['task']=='Division' and r['comparison']=='full' else '975'
        assert (r['lower_gain'],r['upper_gain'])==(r['lower'+k],r['upper'+k])
        assert r['lower99375']<=r['upper99375'] and r['lower95']<=r['upper95']
        assert r['confidence']==float('0.'+k)
    public = [r for r in rows if r['view']=='Public benchmarks']
    assert len(public)==12 and all(r['lower_gain']>0 for r in public)
    assert all(r['panel_role']=='sensitivity' for r in rows if r['panel']=='Clemson10' or
               r['scope'] in ('resolved','single','multiple','experiment'))
    assert {r['comparison'] for r in rows if r['panel']=='Michigan' and r['draws']==6435}=={'expanded','field'}
    assert any(r['nominee']=='orderflow991/peers' and r['comparison']=='previous/orderflow991/peers' for r in rows)


def test_division(rows):
    for study,nominee,history,controls in [(994,'population_joint','history987',11),
                                           (995,'environment_joint','history994',10),
                                           (996,'residuals_joint','history995',10)]:
        subset = [r for r in rows if r['study']==study]
        assert {r['nominee'] for r in subset}=={nominee}
        assert {r['error_metric'] for r in subset}=={'Brier'}
        assert {r['comparison'] for r in subset if r['view']=='Previous field'}=={history}
        assert len([r for r in subset if r['view']=='Controls'])==2*(controls+1)
        refits = [r for r in subset if r['comparison']=='refits']
        assert len(refits)==6 and all(r['selection']=='reselected' for r in refits)
        assert {r['panel'] for r in subset if r['view']=='Full field'}=={'Clemson20','Granada'}


def test_growth(rows):
    comparisons = {r['comparison']:r for r in rows if r['study']==992 and
                   r['panel']=='Pittsburgh' and r['scope']=='date' and r['schedule_role']=='main'}
    assert comparisons['all']['gain']==pytest.approx(-.2629,abs=.00005)
    assert comparisons['new_matched']['gain']==comparisons['controls']['gain']
    assert comparisons['midpoint992']['selection']=='fixed'
    assert comparisons['midpoint992']['view']=='Controls'
    assert {r['draws'] for r in rows if r['task']=='Growth' and r['panel']=='Pittsburgh'
            and r['scope']=='single'}=={2034,32493}


def test_portable_and_identical(rows):
    html = report.render(rows)
    assert 'https://' not in html and '../docs/systems_round991_results.md' in html
    assert 'systems_round991.csv' in html and 'DATA_ROWS' not in html
    assert 'systems_round973' not in html and '974L, which reuses' not in html
    assert '991–996' in html and 'both growth studies' not in html.lower()
    for task in ('Protein','Division'):
        pct = [r['gain_percent'] for r in rows if r['task']==task and r['view']=='Public benchmarks']
        assert f'{min(pct):.2f}–{max(pct):.2f}%' in html
    keys, values = json.loads(html.split('const [keys,values]=')[1].split(';\n')[0])
    assert [keys,*values]==[list(rows[0]),*[list(r.values()) for r in rows]]
    assert list(csv.reader(io.StringIO(report.table(rows))))==[keys,*[list(map(str,v)) for v in values]]


def test_reject_modified_input(tmp_path):
    (tmp_path/'systems_division_population_scores.json').write_text('{}')
    with pytest.raises(ValueError,match='digest'):
        report.source('division_population_scores.json',tmp_path)


def test_primary_sites(rows):
    primary = [r for r in rows if r['view']=='Full field']
    assert Counter(r['task'] for r in primary)==dict(Protein=6,Division=6,Citrate=3,Growth=2)
    assert all(r['gain']==pytest.approx(r['best_rival_error']-r['nominee_error']) for r in primary)
    assert {r['nominee'] for r in primary}=={
        'orderflow991','calibration992','convolution993','population_joint','environment_joint','residuals_joint'}
