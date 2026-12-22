"""Independently map every signed comparison and paired limit to the offline browser."""
from collections import Counter
import csv
import io
import json

import pytest

from scripts import systems_round1011 as report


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
    assert len(entries)==654
    assert {k[1] for k in entries if k[2]==6435}=={'expanded','field'}
    assert sum(r['view']=='Citrate margins' for r in entries.values())==436
    assert sum(r['view']=='Without own mixtures' for r in entries.values())==3
    for s in report.source('citrate_innovations_summary.csv.gz'):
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
    panels = report.source('growth_gradients_scores.json')['panels']
    rows = list(report.growth())
    assert len(rows)==3408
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
    assert [r['nominee'] for r in rows if r['view']=='Full field']==['gradients1012']*2


def test_protein_raw_estimates_and_every_interval():
    panels = report.source('protein_spectrum_scores.json.gz')['sites']
    rows = list(report.protein())
    assert len(rows)==sum(len(p)*2 for p in panels.values()) and len(panels)==6
    convert = lambda d:{k.replace('.',''):v for k,v in d.items()}
    for r in rows:
        key = r['comparison']
        s = panels[r['panel']][key]
        if key.startswith('direct/'):
            assert r['nominee']=='spectrum1013/direct_joint'
        elif key.startswith('previous/'):
            assert r['nominee']==key.split('/',1)[1]
        else:
            assert r['nominee']=='spectrum1013'
        assert r['min_omit_pct']==min(s['omissions']) and r['min_omit']==''
        assert r['winner']==s['winner'] and r['competitors']==s['rivals']
        k = str(r['draws'])
        check_limits(r,convert(s['absolute'][k]),convert(s['intervals'][k]))
    assert len([r for r in rows if r['view']=='Direct protein'])==30
    assert {r['draws'] for r in rows}=={16384,65536}
    assert {r['competitors'] for r in rows if r['view']=='Full field'}=={186736}


@pytest.mark.parametrize('name,number,previous,size',[
    ('boundary',1014,'history1010',106030),('countdown',1015,'history1014',111156)])
def test_division_every_site_and_undefined_percentages(name,number,previous,size):
    panels = report.source('division_'+name+'_scores.json')['panels']
    rows = list(report.division(name,number,previous))
    assert len(rows)==sum(len(p['comparisons']) for site in panels.values() for p in site.values())
    assert {r['nominee'] for r in rows}=={name+'_joint'}
    assert len([r for r in rows if r['view']=='Controls'])==22
    own = report.source('division_'+name+'_issued.json')['names'][:-1]
    assert {r['comparison'] for r in rows if r['view']=='Controls'}=={*own,'assignment'}
    if number==1015:
        # This inherited rival predates the new duration model despite its name.
        earlier = [r for r in rows if r['comparison']=='countdown_no_lineage']
        assert len(earlier)==6 and all(r['view']=='All comparisons' for r in earlier)
    assert {r['comparison'] for r in rows if r['view']=='Previous field'}=={previous}
    assert {r['panel'] for r in rows if r['view']=='Full field'}=={'Clemson20','Granada'}
    assert len([r for r in rows if r['view']=='Sensitivity'])==4
    assert all(r['selection']=='reselected' for r in rows if r['comparison']=='refits')
    assert all(r['competitors']==size for r in rows if r['view']=='Full field')
    for r in rows:
        p = panels[r['panel']][r['scope']]
        s = p['comparisons'][r['comparison']]
        assert r['draws']==p['draws'] and r['winner']==s['winner']
        assert [r['min_omit'],r['max_omit']]==s['omission']
        assert r['undefined']==s['undefined']
        check_limits(r,s['absolute'],s['relative'])
    assert any(r['undefined']>0 and r['lower975_pct']=='' for r in rows)


def test_primary_and_sensitivity_separate(rows):
    assert len({tuple(r[k] for k in ('study','panel','scope','comparison','schedule','draws','margin'))
                for r in rows})==len(rows)
    main = [r for r in rows if r['view']=='Full field']
    assert Counter(r['study'] for r in main)=={1011:3,1012:2,1013:6,1014:2,1015:2}
    assert len([r for r in rows if r['view']=='Public benchmarks'])==10
    assert len([r for r in rows if r['view']=='Comparable inputs'])==8
    assert len([r for r in rows if r['view']=='Sensitivity'])==14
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
    assert '1011–1015' in html and 'systems_round1011.csv' in html
    assert 'systems_round973' not in html and '974L, which reuses' not in html
    assert 'Citrate margins' in html and 'Direct protein' in html
    keys, values = json.loads(html.split('const [keys,values]=')[1].split(';\n')[0])
    assert [keys,*values]==[list(rows[0]),*[list(r.values()) for r in rows]]
    assert list(csv.reader(io.StringIO(report.table(rows))))==[keys,*[list(map(str,v)) for v in values]]
    for r in rows:
        assert r['view']=='All comparisons' or "'"+r['view']+"':" in html


def test_reject_modified_input(tmp_path):
    for name in report.PINS:
        (tmp_path/('systems_'+name)).write_text('{}')
        with pytest.raises(ValueError,match='digest'):
            report.source(name,tmp_path)
