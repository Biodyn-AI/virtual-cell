"""Validate the historical score transcription, cohort roles and portable report."""
from collections import Counter
import csv
import io
import json

import pytest

from scripts import systems_round983 as report


@pytest.fixture(scope="module")
def rows():
    return list(report.comparisons())


def test_complete(rows):
    assert Counter(r['study'] for r in rows)=={
        983:552,984:2032,985:158,986:2298,987:2370,988:2256}
    assert len({tuple(r[k] for k in ('study','panel','scope','comparison','schedule','draws'))
                for r in rows})==len(rows)
    primary = [r for r in rows if r['view']=='Full field']
    assert len(primary)==17 and all(r['panel_role']=='primary' and r['schedule_role']=='main' for r in primary)
    assert len([r for r in rows if r['view']=='Comparable inputs'])==8


def test_transcription(rows):
    for r in rows:
        k = '99375' if r['task']=='Division' and r['comparison']=='full' else '975'
        assert (r['lower_gain'],r['upper_gain'])==(r['lower'+k],r['upper'+k])
        assert r['lower99375']<=r['upper99375'] and r['lower95']<=r['upper95']
        assert r['confidence']==float('0.'+k)
    public = [r for r in rows if r['view']=='Public benchmarks']
    assert len(public)==10 and all(r['lower_gain']>0 for r in public)
    assert all(r['panel_role']=='sensitivity' for r in rows if r['panel']=='Clemson10' or
               r['scope'] in ('resolved','single','multiple','experiment'))
    assert {r['comparison'] for r in rows if r['panel']=='Michigan' and r['draws']==6435}=={'expanded','field'}
    assert any(r['nominee']=='costain983/peers' and r['comparison']=='previous/costain983/peers' for r in rows)


def test_division(rows):
    for study,nominee,history,controls in [(986,'duel_joint','history981',12),
                                           (987,'prevalence_joint','history986',10)]:
        subset = [r for r in rows if r['study']==study]
        assert {r['nominee'] for r in subset}=={nominee}
        assert {r['error_metric'] for r in subset}=={'Brier'}
        assert {r['comparison'] for r in subset if r['view']=='Previous field'}=={history}
        assert len([r for r in subset if r['view']=='Controls'])==2*(controls+1)
        granada, = [r for r in subset if r['view']=='Full field' and r['panel']=='Granada']
        assert granada['gain_percent']==pytest.approx(-.40617226135891066)


def test_growth(rows):
    comparisons = {r['comparison']:r for r in rows if r['study']==984 and
                   r['panel']=='Pittsburgh' and r['scope']=='date' and r['schedule_role']=='main'}
    assert comparisons['all']['upper_gain']==pytest.approx(-.02151269343358049)
    assert comparisons['matched']['upper_gain']<0<comparisons['new_matched']['upper_gain']
    assert comparisons['switch984']['selection']=='fixed'
    assert comparisons['switch984']['view']=='Controls'
    assert {r['draws'] for r in rows if r['task']=='Growth' and r['panel']=='Pittsburgh'
            and r['scope']=='single'}=={2034,32493}


def test_portable_and_identical(rows):
    html = report.render(rows)
    assert 'https://' not in html and '../docs/systems_round983_results.md' in html
    assert 'systems_round983.csv' in html and 'DATA_ROWS' not in html
    assert 'systems_round973' not in html and '974L, which reuses' not in html
    assert '0.94–2.45%' in html and '9.79–17.24%' in html
    keys, values = json.loads(html.split('const [keys,values]=')[1].split(';\n')[0])
    assert [keys,*values]==[list(rows[0]),*[list(r.values()) for r in rows]]
    assert list(csv.reader(io.StringIO(report.table(rows))))==[keys,*[list(map(str,v)) for v in values]]


def test_reject_modified_input(tmp_path):
    (tmp_path/'systems_division_duel_scores.json').write_text('{}')
    with pytest.raises(ValueError,match='digest'):
        report.source('division_duel_scores.json',tmp_path)


def test_thinning_and_primary_intervals(rows):
    primary = [r for r in rows if r['view']=='Full field']
    assert all(r['gain']<0 and r['upper_gain']<0 for r in primary)
    assert Counter(r['task'] for r in primary)==dict(Protein=6,Division=4,Citrate=3,Growth=4)
    thinning = [r for r in rows if r['study']==988]
    assert {r['nominee'] for r in thinning}=={'thinning988'}
    assert len([r for r in thinning if r['view']=='Controls'])==20
    sri = {r['comparison']:r for r in thinning if r['panel']=='SRI' and
           r['scope']=='date' and r['schedule_role']=='main'}
    assert sri['all']['gain']==pytest.approx(-.05128210146933121)
    assert sri['matched']['upper_gain']<0<sri['new_matched']['upper_gain']
