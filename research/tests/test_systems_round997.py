"""Validate the historical score transcription, cohort roles and portable report."""
from collections import Counter
import csv
import io
import json

import pytest

from scripts import systems_round997 as report


@pytest.fixture(scope="module")
def rows():
    return list(report.comparisons())


def test_complete(rows):
    counts = Counter(r['study'] for r in rows)
    assert counts=={997:792,998:2720,999:465,1000:2664,1001:2736,1002:680}
    assert len({tuple(r[k] for k in ('study','task','panel','scope','comparison','schedule','draws'))
                for r in rows})==len(rows)
    primary = [r for r in rows if r['view']=='Full field']
    assert len(primary)==15 and all(r['panel_role']=='primary' and r['schedule_role']=='main' for r in primary)
    comparable = [r for r in rows if r['view']=='Comparable inputs']
    assert len(comparable)==8
    assert {r['comparison'] for r in comparable}=={'refits','matched','new_matched'}


def test_transcription(rows):
    for r in rows:
        k = '99375' if r['task']=='Division' and r['comparison']=='full' else '975'
        assert (r['lower_gain'],r['upper_gain'])==(r['lower'+k],r['upper'+k])
        assert r['lower99375']<=r['upper99375'] and r['lower95']<=r['upper95']
        assert r['confidence']==float('0.'+k)
    public = [r for r in rows if r['view']=='Public benchmarks']
    assert len(public)==10 and sum(r['lower_gain']>0 for r in public)==9
    assert [(r['study'],r['panel']) for r in public if r['lower_gain']<=0]==[(1001,'Clemson20')]
    assert all(r['panel_role']=='sensitivity' for r in rows if r['panel']=='Clemson10' or
               r['scope'] in ('resolved','single','multiple','experiment'))
    assert {r['comparison'] for r in rows if r['study']==999 and r['panel']=='Michigan' and r['draws']==6435}=={'expanded','field'}
    assert any(r['nominee']=='specialists997/marker' and r['comparison']=='previous/specialists997/marker' for r in rows)


def test_division(rows):
    for study,nominee,history,controls in [(1000,'analogues_joint','history996',9),
                                           (1001,'attention_joint','history1000',10)]:
        subset = [r for r in rows if r['study']==study]
        assert {r['nominee'] for r in subset}=={nominee}
        assert {r['error_metric'] for r in subset}=={'Brier'}
        assert {r['comparison'] for r in subset if r['view']=='Previous field'}=={history}
        assert len([r for r in subset if r['view']=='Controls'])==2*(controls+1)
        refits = [r for r in subset if r['comparison']=='refits']
        assert len(refits)==6 and all(r['selection']=='reselected' for r in refits)
        assert {r['panel'] for r in subset if r['view']=='Full field'}=={'Clemson20','Granada'}


def test_growth(rows):
    comparisons = {r['comparison']:r for r in rows if r['study']==998 and
                   r['panel']=='Pittsburgh' and r['scope']=='date' and r['schedule_role']=='main'}
    assert comparisons['all']['gain']==pytest.approx(-.12327,abs=.00005)
    assert comparisons['new_matched']['gain']==comparisons['controls']['gain']
    assert {comparisons[k]['selection'] for k in ('winner988','previous988')}=={'fixed'}
    assert comparisons['displaced998']['selection']=='fixed'
    assert comparisons['displaced998']['view']=='Controls'
    assert {r['draws'] for r in rows if r['task']=='Growth' and r['panel']=='Pittsburgh'
            and r['scope']=='single'}=={2034,32493}


def test_portable_and_identical(rows):
    html = report.render(rows)
    assert 'https://' not in html and '../docs/systems_round997_results.md' in html
    assert 'systems_round997.csv' in html and 'DATA_ROWS' not in html
    assert 'systems_round973' not in html and '974L, which reuses' not in html
    assert '997–1002' in html and 'both growth studies' not in html.lower()
    for task in ('Protein','Division'):
        pct = [r['gain_percent'] for r in rows if r['task']==task and r['view']=='Public benchmarks']
        assert f'{min(pct):.2f}–{max(pct):.2f}%' in html
    keys, values = json.loads(html.split('const [keys,values]=')[1].split(';\n')[0])
    assert [keys,*values]==[list(rows[0]),*[list(r.values()) for r in rows]]
    assert list(csv.reader(io.StringIO(report.table(rows))))==[keys,*[list(map(str,v)) for v in values]]


def test_reject_modified_input(tmp_path):
    (tmp_path/'systems_division_analogues_scores.json').write_text('{}')
    with pytest.raises(ValueError,match='digest'):
        report.source('division_analogues_scores.json',tmp_path)


def test_primary_sites(rows):
    primary = [r for r in rows if r['view']=='Full field']
    assert Counter(r['task'] for r in primary)==dict(Protein=6,Division=4,Citrate=3,Growth=2)
    assert all(r['gain']==pytest.approx(r['best_rival_error']-r['nominee_error']) for r in primary)
    assert {r['nominee'] for r in primary}=={
        'specialists997','copula998','kriging999','analogues_joint','attention_joint'}


def test_hidden_compounds_are_separate_and_exact(rows):
    hidden = [r for r in rows if r['task']=='Hidden compound' and r['study']==999]
    assert len(hidden)==283
    assert {r['panel_role'] for r in hidden}=={'secondary'}
    assert {r['comparison'] for r in hidden if r['view']=='Hidden compounds'}=={'field','previous'}
    assert len([r for r in hidden if r['view']=='Hidden compounds'])==6
    assert len([r for r in hidden if r['view']=='Hidden controls'])==3*45
    assert {r['competitors'] for r in hidden if r['comparison']=='field'}=={45}
    assert [r['comparison'] for r in hidden if r['draws']==6435]==['field']
    assert not any(r['view']=='Full field' for r in hidden)
    main = [r for r in hidden if r['view']=='Hidden compounds']
    assert all(r['gain_percent']>0 and r['min_omit']>0 for r in main if r['comparison']=='previous')
    assert all(r['gain_percent']<0 for r in main if r['comparison']=='field')
    assert [r['panel'] for r in main if r['lower_gain']>0]==['Texas']
    source = report.source('citrate_kriging_auxiliary.json')
    for r in hidden:
        item, = [s for s in source['sites'][r['panel']]['intervals']
                 if s['comparison']==r['comparison'] and s['draws']==r['draws'] and s['margin']==0]
        for k in ('95','975','99375'):
            for side in ('lower','upper'):
                assert r[side+k]==item[side+k] and r[side+k+'_pct']==item[side+k+'_pct']
        assert r['min_omit']==item['min_omit'] and r['winner']==item['winner']
    page = report.render(rows)
    assert '<option>Hidden compound</option>' in page
    assert "'Hidden compounds':" in page and "'Hidden controls':" in page
    assert 'systems_citrate_kriging_auxiliary.json' in page


def test_transport_distinguishes_secondary_rosters(rows):
    hidden = [r for r in rows if r['study']==1002]
    assert len(hidden)==680 and all(r['panel_role']=='secondary' for r in hidden)
    assert {r['scope'] for r in hidden}=={'shared six','all eligible'}
    assert {r['comparison'] for r in hidden if r['draws']==6435}=={'field','older','before','controls'}
    assert all(r['task']=='Hidden compound' and r['nominee']=='transport1002' for r in hidden)
    main = [r for r in hidden if r['view']=='Hidden compounds']
    assert len(main)==18 and {r['competitors'] for r in main}=={38,46,52}
    assert all(r['gain_percent']<0 for r in main if r['comparison']=='field')
    by_key = {(r['panel'],r['scope'],r['comparison'],r['draws']):r for r in hidden}
    for r in report.source('compound_transport_checks.csv.gz'):
        if float(r['margin'])!=0:
            continue
        scope = 'shared six' if r['roster']=='shared' else 'all eligible'
        item = by_key[r['site'],scope,r['comparison'],int(r['draws'])]
        for k in ('lower975','upper975_pct','min_omit','gain','rival_loss'):
            assert item[k if k!='rival_loss' else 'best_rival_error']==float(r[k])
