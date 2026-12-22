"""Independently map every signed comparison and paired limit to the offline browser."""
from collections import Counter
import csv
import io
import json

import pytest

from scripts import systems_round1031 as report


@pytest.fixture(scope="module")
def rows():
    return list(report.comparisons())


def check_limits(row,absolute,relative=None):
    for level in ('95','975','99375'):
        for i,side in enumerate(('lower','upper')):
            assert row[side+level]==absolute[level][i]
            expect = relative[level][i] if relative is not None else ''
            assert row[side+level+'_pct']==expect


def test_citrate_includes_margins_and_all_exact_draws():
    entries = {(r['panel'],r['comparison'],r['draws'],r['margin']):r for r in report.citrate()}
    assert len(entries)==798
    assert {k[1] for k in entries if k[2]==6435}=={'expanded','field'}
    assert sum(r['view']=='Citrate margins' for r in entries.values())==532
    assert sum(r['view']=='Without own mixtures' for r in entries.values())==3
    for s in report.source('citrate_bridge_summary.csv.gz'):
        r = entries[s['site'],s['comparison'],int(s['draws']),float(s['margin'])]
        assert (r['winner'],r['min_omit'],r['gain'],r['gain_percent'])==(
            s['winner'],float(s['min_omit']),float(s['gain']),float(s['gain_pct']))
        assert r['competitors']==int(s['competitors'])
        assert r['gain']==pytest.approx((1-r['margin'])*r['best_rival_error']-r['nominee_error'])
        for level in ('95','975','99375'):
            for side in ('lower','upper'):
                for suffix in ('','_pct'):
                    key = side+level+suffix
                    assert r[key]==float(s[key])
        if r['margin']:
            assert r['view']=='Citrate margins'


def test_growth_crossed_reselection_and_long_fixed_draws():
    panels = report.source('growth_conditional_scores.json')['panels']
    rows = list(report.growth())
    assert len(rows)==4080
    assert {r['competitors'] for r in rows if r['view']=='Full field'}=={117691}
    assert {r['competitors'] for r in rows if r['view']=='Comparable inputs'}=={10,9045}
    assert {r['competitors'] for r in rows if r['view']=='Previous field'}=={112897}
    for r in rows:
        code = {'Pittsburgh':'FG','SRI':'FF'}[r['panel']]+'_'+r['scope']
        p = panels[code]
        s = p['groups'][r['comparison']]
        fixed = r['schedule_role']=='alternate'
        assert r['draws']==p['fixed_draws' if fixed else 'draws']
        assert r['winner']==s['winner'] and r['min_omit']==s['worst_deletion']
        assert r['selection']==('fixed' if 'fixed_ci' in s else 'reselected')
        check_limits(r,{k[2:]:v for k,v in s['fixed_ci' if fixed else 'ci'].items()})
    assert {r['comparison'] for r in rows if r['view']=='Comparable inputs'}=={'matched','new_matched'}
    assert {r['draws'] for r in rows if r['panel']=='Pittsburgh' and r['scope']=='single'}=={2034,32493}
    assert [r['nominee'] for r in rows if r['view']=='Full field']==['conditional1033']*2


def test_protein_controls_and_every_interval():
    panels = report.source('protein_coalitions_scores.json.gz')['sites']
    rows = list(report.protein())
    assert len(rows)==1392==sum(len(p)*2 for p in panels.values()) and len(panels)==6
    convert = lambda d:{k.replace('.',''):v for k,v in d.items()}
    for r in rows:
        key = r['comparison']
        s = panels[r['panel']][key]
        if key.startswith('previous/'):
            assert r['nominee']==key.split('/',1)[1]
        else:
            assert r['nominee']=='coalitions1031'
        assert r['min_omit_pct']==min(s['omissions']) and r['min_omit']==''
        assert r['winner']==s['winner'] and r['competitors']==s['rivals']
        k = str(r['draws'])
        check_limits(r,convert(s['absolute'][k]),convert(s['intervals'][k]))
    assert not any(r['view']=='Direct protein' for r in rows)
    assert {r['draws'] for r in rows}=={16384,65536}
    assert {r['competitors'] for r in rows if r['view']=='Full field'}=={219841}


@pytest.mark.parametrize('name,number,history,previous,count,expected',[
    ('growthclock',1034,'history1030',132871,138601,3384),
    ('horizons',1035,'history1034',138602,144453,3456),
    ('direction',1036,'history1035',144454,150426,3528),
])
def test_division_every_site_and_undefined_percentages(name,number,history,previous,count,expected):
    panels = report.source(f'division_{name}_scores.json')['panels']
    rows = [r for r in report.division() if r['study']==number]
    assert len(rows)==expected==sum(len(p['comparisons']) for site in panels.values() for p in site.values())
    assert {r['nominee'] for r in rows}=={name+'_joint'}
    assert len([r for r in rows if r['view']=='Controls'])==22
    own = report.source(f'division_{name}_issued.json')['names'][:-1]
    assert {r['comparison'] for r in rows if r['view']=='Controls'}=={*own,'assignment'}
    assert {r['comparison'] for r in rows if r['view']=='Previous field'}=={history}
    assert {r['competitors'] for r in rows if r['view']=='Previous field'}=={previous}
    assert {r['panel'] for r in rows if r['view']=='Full field'}=={'Clemson20','Granada'}
    assert len([r for r in rows if r['view']=='Sensitivity'])==4
    assert all(r['selection']=='reselected' for r in rows if r['comparison']=='refits')
    assert all(r['competitors']==count for r in rows if r['view']=='Full field')
    for r in rows:
        p = panels[r['panel']][r['scope']]
        s = p['comparisons'][r['comparison']]
        assert r['draws']==p['draws'] and r['winner']==s['winner']
        assert [r['min_omit'],r['max_omit']]==s['omission']
        assert r['undefined']==s['undefined']
        check_limits(r,s['absolute'],s['relative'])
    assert any(r['undefined']>0 and r['lower975_pct']=='' for r in rows)


def test_primary_and_sensitivity_separate(rows):
    assert len(rows)==16638
    assert len({tuple(r[k] for k in ('study','panel','scope','comparison','schedule','draws','margin'))
                for r in rows})==len(rows)
    main = [r for r in rows if r['view']=='Full field']
    assert Counter(r['study'] for r in main)=={1032:3,1033:2,1031:6,1034:2,1035:2,1036:2}
    assert len([r for r in rows if r['view']=='Public benchmarks'])==12
    assert len([r for r in rows if r['view']=='Comparable inputs'])==10
    assert len([r for r in rows if r['view']=='Sensitivity'])==18
    assert all(r['panel_role']=='primary' and r['schedule_role']=='main' and r['margin']==0 for r in main)
    for r in rows:
        level = '99375' if r['task']=='Division' and r['comparison']=='full' else '975'
        assert (r['lower_gain'],r['upper_gain'])==(r['lower'+level],r['upper'+level])
        assert r['confidence']==float('0.'+level)
        assert r['gain']==pytest.approx((1-r['margin'])*r['best_rival_error']-r['nominee_error'])
        if r['panel']=='Clemson10' or r['scope'] in ('resolved','single','multiple','experiment'):
            assert r['panel_role']=='sensitivity'


def test_offline_page_and_csv_match_all_cells(rows):
    html = report.render(rows)
    assert 'https://' not in html and 'DATA_ROWS' not in html
    assert '1031–1036' in html and 'systems_round1031.csv' in html
    assert 'systems_round973' not in html and '974L, which reuses' not in html
    assert 'Citrate margins' in html and 'Direct protein' not in html
    keys, values = json.loads(html.split('const [keys,values]=')[1].split(';\n')[0])
    assert [keys,*values]==[list(rows[0]),*[list(r.values()) for r in rows]]
    assert list(csv.reader(io.StringIO(report.table(rows))))==[keys,*[list(map(str,v)) for v in values]]
    for r in rows:
        assert r['view']=='All comparisons' or "'"+r['view']+"':" in html


def test_no_stale_context(rows):
    page = report.render(rows)
    assert 'systems_changes1036.html' in page
    assert '9,045' in page and '5,460' not in page
    assert 'systems_citrate_bridge_results.md' in page
    assert 'systems_round1025.html' in page


def test_reject_modified_input(tmp_path):
    for name in report.PINS:
        (tmp_path/('systems_'+name)).write_text('{}')
        with pytest.raises(ValueError,match='digest'):
            report.source(name,tmp_path)


def test_primary_forecasts_and_controls_use_the_signed_receipts():
    source,pins = report.source,report.PINS
    certificate = source('citrate_bridge_assessment.json')
    assert certificate['predictions']==pins['citrate_bridge_issued.json']
    assert certificate['summary_sha256']==pins['citrate_bridge_summary.csv.gz']
    citrate = source('citrate_bridge_issued.json')
    assert {r['nominee'] for r in report.citrate()}=={citrate['methods'][-1]}
    assert source('growth_conditional_scores.json')['issued']==pins['growth_conditional_issued.json']
    protein = source('protein_coalitions_issued.json')
    assert source('protein_coalitions_scores.json.gz')['issue']==pins['protein_coalitions_issued.json']
    assert {r['nominee'] for r in report.protein() if r['comparison'].startswith('previous/')}==set(protein['names'])
    assert {r['nominee'] for r in report.protein() if r['view']=='Full field'}=={protein['names'][0]}
