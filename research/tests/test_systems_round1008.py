"""Cross-check every round 1008 source, role, interval and offline row."""
import csv
from collections import Counter
import io
import json
import pytest
from scripts import systems_round1008 as report


@pytest.fixture(scope="module")
def rows():
    return list(report.comparisons())


def test_complete(rows):
    growth = report.source('growth_absence_scores.json')['panels']
    expected = sum(key in s for p in growth.values() for s in p['groups'].values()
                   for key in ('ci','fixed_ci'))
    assert len(growth)==8
    assert Counter(r['study'] for r in rows)=={1008:expected,1009:206,1010:2880}
    assert len({tuple(r[k] for k in ('study','panel','scope','comparison','schedule','draws'))
                for r in rows})==len(rows)
    primary = [r for r in rows if r['view']=='Full field']
    assert Counter(r['task'] for r in primary)==dict(Division=2,Citrate=3,Growth=2)
    assert all(r['panel_role']=='primary' and r['schedule_role']=='main' for r in primary)
    assert {r['nominee'] for r in rows}=={'absence1008','thresholds1009','transfer_joint'}
    comparable = [r for r in rows if r['view']=='Comparable inputs']
    assert len(comparable)==6
    assert {r['comparison'] for r in comparable}=={'refits','matched','new_matched'}


def test_paired_limits(rows):
    for r in rows:
        k = '99375' if r['task']=='Division' and r['comparison']=='full' else '975'
        assert (r['lower_gain'],r['upper_gain'])==(r['lower'+k],r['upper'+k])
        assert r['lower99375']<=r['upper99375'] and r['lower95']<=r['upper95']
        assert r['confidence']==float('0.'+k)
        assert r['gain']==pytest.approx(r['best_rival_error']-r['nominee_error'])
    assert all(r['panel_role']=='sensitivity' for r in rows if r['panel']=='Clemson10' or
               r['scope'] in ('resolved','single','multiple','experiment'))
    assert len([r for r in rows if r['view']=='Public benchmarks'])==2


def test_division(rows):
    division = [r for r in rows if r['study']==1010]
    assert {r['comparison'] for r in division if r['view']=='Previous field'}=={'history1007'}
    assert len([r for r in division if r['view']=='Controls'])==22
    refits = [r for r in division if r['comparison']=='refits']
    assert len(refits)==6 and all(r['selection']=='reselected' for r in refits)
    assert {r['panel'] for r in division if r['view']=='Full field'}=={'Clemson20','Granada'}
    before, = [r for r in division if r['view']=='Previous field' and r['panel']=='Clemson20']
    after, = [r for r in division if r['view']=='Full field' and r['panel']=='Clemson20']
    assert before['gain']>0 and after['upper_gain']<0
    assert after['draws']==46656


def test_growth(rows):
    source = report.source('growth_absence_scores.json')['panels']
    group = [r for r in rows if r['study']==1008]
    sites = {'SRI':'FF','Pittsburgh':'FG'}
    for r in group:
        panel = source[sites[r['panel']]+'_'+r['scope']]
        item = panel['groups'][r['comparison']]
        fixed = r['schedule_role']=='alternate'
        assert r['draws']==panel['fixed_draws' if fixed else 'draws']
        assert r['winner']==item['winner']
        for k in ('95','975','99375'):
            assert [r['lower'+k],r['upper'+k]]==item['fixed_ci' if fixed else 'ci']['0.'+k]
    assert all(r['selection']=='fixed' for r in group if r['comparison']=='challenger')
    assert {r['comparison'] for r in group if r['view']=='Controls'}>={'count1008','rotated1008','controls'}
    assert {r['draws'] for r in group if r['panel']=='Pittsburgh' and r['scope']=='single'}=={2034,32493}


def test_citrate(rows):
    donor = [r for r in rows if r['study']==1009]
    assert {r['comparison'] for r in donor if r['draws']==6435}=={'expanded','field'}
    assert {r['comparison'] for r in donor}>={'disagreement1004','disagreement1004/rotated','Michigan1004'}
    by_key = {(r['panel'],r['comparison'],r['draws']):r for r in donor}
    for r in report.source('citrate_thresholds_summary.csv.gz'):
        if float(r['margin'])!=0:
            continue
        item = by_key[r['site'],r['comparison'],int(r['draws'])]
        for k in ('95','975','99375'):
            for side in ('lower','upper'):
                assert item[side+k]==float(r[side+k])
                assert item[side+k+'_pct']==float(r[side+k+'_pct'])
        assert item['min_omit']==float(r['min_omit']) and item['winner']==r['winner']


def test_portable_and_identical(rows):
    html = report.render(rows)
    assert 'https://' not in html and '../docs/systems_round1003_results.md' in html
    assert 'systems_round1008.csv' in html and 'DATA_ROWS' not in html
    assert 'systems_round973' not in html and '974L, which reuses' not in html
    assert '1008–1010' in html and 'both growth studies' not in html.lower()
    assert '1.69–2.70%' in html and '1.25–1.66%' in html
    assert '0.17–2.75%' in html and '2.30–5.11%' in html
    assert 'the Michigan interval' in html
    assert 'Protein' not in html and 'Hidden compound' not in html
    pct = [r['gain_percent'] for r in rows if r['view']=='Public benchmarks']
    assert f'{min(pct):.2f}–{max(pct):.2f}%' in html
    keys, values = json.loads(html.split('const [keys,values]=')[1].split(';\n')[0])
    assert [keys,*values]==[list(rows[0]),*[list(r.values()) for r in rows]]
    assert list(csv.reader(io.StringIO(report.table(rows))))==[keys,*[list(map(str,v)) for v in values]]


def test_reject_modified_input(tmp_path):
    for name in report.PINS:
        (tmp_path/('systems_'+name)).write_text('{}')
        with pytest.raises(ValueError,match='digest'):
            report.source(name,tmp_path)
