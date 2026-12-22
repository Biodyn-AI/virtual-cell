"""Audit the portable round report against the five authenticated historical sources."""
from collections import Counter
import csv
import io
import json

import pytest

from scripts import systems_round1003 as report


@pytest.fixture(scope="module")
def rows():
    return list(report.comparisons())


def test_complete(rows):
    source = report.source('division_maturity_scores.json')
    expected = sum(len(p['comparisons']) for splits in source['panels'].values() for p in splits.values())
    assert Counter(r['study'] for r in rows)=={1003:2944,1004:188,1005:912,1006:790,1007:expected}
    assert len({tuple(r[k] for k in ('study','task','panel','scope','comparison','schedule','draws'))
                for r in rows})==len(rows)
    primary = [r for r in rows if r['view']=='Full field']
    assert Counter(r['task'] for r in primary)==dict(Protein=6,Division=2,Citrate=3,Growth=2)
    assert all(r['panel_role']=='primary' and r['schedule_role']=='main' for r in primary)
    assert all(r['gain']==pytest.approx(r['best_rival_error']-r['nominee_error']) for r in primary)
    assert {r['nominee'] for r in primary}=={
        'distillation1005','signal1003','disagreement1004','maturity_joint'}
    comparable = [r for r in rows if r['view']=='Comparable inputs']
    assert len(comparable)==6
    assert {r['comparison'] for r in comparable}=={'refits','matched','new_matched'}


def test_paired_limits(rows):
    for r in rows:
        k = '99375' if r['task']=='Division' and r['comparison']=='full' else '975'
        assert (r['lower_gain'],r['upper_gain'])==(r['lower'+k],r['upper'+k])
        assert r['lower99375']<=r['upper99375'] and r['lower95']<=r['upper95']
        assert r['confidence']==float('0.'+k)
    assert all(r['panel_role']=='sensitivity' for r in rows if r['panel']=='Clemson10' or
               r['scope'] in ('resolved','single','multiple','experiment'))
    assert len([r for r in rows if r['view']=='Public benchmarks'])==8


def test_protein_and_division(rows):
    assert any(r['nominee']=='distillation1005/single' and
               r['comparison']=='previous/distillation1005/single' for r in rows)
    primary = [r for r in rows if r['view']=='Full field' and r['study']==1005]
    assert all(r['upper_gain']<0 for r in primary)
    cava, = [r for r in primary if r['panel']=='CAVA']
    assert cava['gain_percent']==pytest.approx(-.313859,abs=.000001)
    division = [r for r in rows if r['study']==1007]
    assert {r['comparison'] for r in division if r['view']=='Previous field'}=={'history1001'}
    assert len([r for r in division if r['view']=='Controls'])==22
    refits = [r for r in division if r['comparison']=='refits']
    assert len(refits)==6 and all(r['selection']=='reselected' for r in refits)
    assert {r['panel'] for r in division if r['view']=='Full field'}=={'Clemson20','Granada'}


def test_growth(rows):
    comparisons = {r['comparison']:r for r in rows if r['study']==1003 and
                   r['panel']=='Pittsburgh' and r['scope']=='date' and r['schedule_role']=='main'}
    assert comparisons['all']['gain']==pytest.approx(-.333389627)
    assert comparisons['gaussian1003']['selection']=='fixed'
    assert comparisons['expectation1003']['view']=='Controls'
    assert {r['draws'] for r in rows if r['task']=='Growth' and r['panel']=='Pittsburgh'
            and r['scope']=='single'}=={2034,32493}


def test_donor_endpoints(rows):
    hidden = [r for r in rows if r['study']==1006]
    assert all(r['task']=='Hidden compound' and r['panel_role']=='secondary' and
               r['nominee']=='partners1006' for r in hidden)
    main = [r for r in hidden if r['view']=='Hidden compounds']
    assert len(main)==24 and {r['competitors'] for r in main}=={38,46,53,60}
    assert {r['scope'] for r in hidden}=={'shared six','all eligible'}
    assert all(r['gain_percent']<0 for r in main if r['comparison']=='field')
    assert {r['comparison'] for r in hidden if r['draws']==6435}=={'field','older','before','controls','kriging'}
    assert {r['comparison'] for r in rows if r['study']==1004 and r['draws']==6435}=={'expanded','field'}
    for study,path in [(1004,'citrate_disagreement_summary.csv.gz'),(1006,'compound_partners_checks.csv.gz')]:
        by_key = {(r['panel'],r['scope'],r['comparison'],r['draws']):r for r in rows if r['study']==study}
        for r in report.source(path):
            if float(r['margin'])!=0:
                continue
            scope = {'all':'all eligible','shared':'shared six',None:'held donor'}[r.get('roster')]
            item = by_key[r['site'],scope,r['comparison'],int(r['draws'])]
            for k in ('95','975','99375'):
                for side in ('lower','upper'):
                    assert item[side+k]==float(r[side+k])
                    assert item[side+k+'_pct']==float(r[side+k+'_pct'])
            assert item['min_omit']==float(r['min_omit']) and item['winner']==r['winner']


def test_portable_and_identical(rows):
    html = report.render(rows)
    assert 'https://' not in html and '../docs/systems_round1003_results.md' in html
    assert 'systems_round1003.csv' in html and 'DATA_ROWS' not in html
    assert 'systems_round973' not in html and '974L, which reuses' not in html
    assert '1003–1007' in html and 'both growth studies' not in html.lower()
    assert '<option>Hidden compound</option>' in html and "'Hidden compounds':" in html
    for task in ('Protein','Division'):
        pct = [r['gain_percent'] for r in rows if r['task']==task and r['view']=='Public benchmarks']
        assert f'{min(pct):.2f}–{max(pct):.2f}%' in html
    keys, values = json.loads(html.split('const [keys,values]=')[1].split(';\n')[0])
    assert [keys,*values]==[list(rows[0]),*[list(r.values()) for r in rows]]
    assert list(csv.reader(io.StringIO(report.table(rows))))==[keys,*[list(map(str,v)) for v in values]]


def test_reject_modified_input(tmp_path):
    for name in report.PINS:
        (tmp_path/('systems_'+name)).write_text('{}')
        with pytest.raises(ValueError,match='digest'):
            report.source(name,tmp_path)
