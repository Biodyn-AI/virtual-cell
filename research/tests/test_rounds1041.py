"""Regression checks against the five frozen study reports."""
from collections import Counter
import csv
from html.parser import HTMLParser
import io
import json
import math

from scripts import rounds1041 as board


def test_roster_and_original_nominees():
    rows = board.comparisons()
    assert len(rows) == len({(r['study'],r['panel'],r['role']) for r in rows}) == 51
    core = [r for r in rows if r['round'] == 'core']
    matched = [r for r in core if r['role'] == 'matched']
    assert len(matched) == len({r['panel'] for r in core}) == 13
    assert Counter(r['study'] for r in matched) == {1038:3,1039:2,1040:2,1041:6}
    assert all(r['gain_percent'] < 0 and r['worst_omission'] < 0 for r in matched)
    assert all(r['upper_975'] < 0 for r in matched)
    assert sum(r['role']=='previous' and r['gain_percent']>0 for r in core) == 10
    clear = {r['panel'] for r in core if r['role']=='previous' and
             min(r['lower_975'],r['worst_omission'])>0}
    assert clear == {'Clemson 20×','Granada','Melbourne'}
    public = [r for r in core if r['role']=='public' and r['headline']]
    assert len(public) == 8
    assert all(r['lower_975'] > 0 and r['worst_omission'] > 0 for r in public)
    extra = [r for r in rows if r['round']=='follow-up']
    assert len(extra)==9 and {r['nominee'] for r in extra}=={'crossover1042'}
    assert {r['panel'] for r in extra} == {r['panel'] for r in rows if r['study']==1040}
    assert not any(r['headline'] for r in rows if r['panel']=='Clemson 10×')
    assert sum(r['role']=='public' and r['gain']<0 for r in extra)==1


def test_units_comparators_and_intervals():
    all_rows = board.comparisons()
    for r in all_rows:
        assert math.isclose(r['gain'], r['rival_loss']-r['loss'], abs_tol=1.e-13)
        assert math.isclose(r['gain_percent'], 100*r['gain']/r['rival_loss'], abs_tol=1.e-10)
        assert r['lower_975'] <= r['upper_975']
        assert r['omission_unit'] == ('%' if r['study']==1041 else r['metric'])
        assert (r['lower_975_percent'] is None) == (r['study']==1039 or
               (r['role']=='matched' and r['panel']=='Clemson 10×'))
    def one(study,panel,role='matched'):
        return next(r for r in all_rows if (r['study'],r['panel'],r['role'])==(study,panel,role))
    assert one(1038,'Michigan brain')['rivals']==1733886
    assert one(1038,'Michigan brain','expanded')['rivals']==1738029
    assert one(1039,'SRI')['winner']=='timeless1039'
    assert one(1039,'SRI')['rivals']==9091
    assert round(one(1039,'Pittsburgh')['lower_975'],6)==-1.085940
    assert one(1039,'Pittsburgh','previous')['winner']=='conditional1033'
    assert one(1041,'Berlin')['rivals']==220077
    assert one(1041,'Miami','previous')['winner']=='shared1037'
    assert one(1040,'Clemson 20×')['nominee']=='transition1040'
    assert one(1040,'Clemson 20×')['winner']=='transition1040_full'
    assert one(1042,'Granada','previous')['winner']=='transition1040'
    assert one(1042,'Granada')['rivals']==150500


def test_offline_page_and_csv():
    rows = board.comparisons()
    html,raw = board.render(rows), board.csv_text(rows)
    exported = list(csv.DictReader(io.StringIO(raw)))
    assert len(exported)==51
    assert [float(row['gain_percent']) for row in exported]==[r['gain_percent'] for r in rows]
    class Links(HTMLParser):
        def handle_starttag(self, name, attrs):
            if name=='a':
                links.add(dict(attrs)['href'])
    links=set()
    Links().feed(html)
    assert all((board.ROOT/k).is_file() for k in links if k!='rounds1041.csv' and not k.startswith('#'))
    assert all(f'id="{k[1:]}"' in html for k in links if k.startswith('#'))
    assert set(board.SOURCES.values())<=links
    assert html.count('<details>')==17
    assert 'site proxy' in html and 'same three' in html
    assert 'https:' not in html and 'http:' not in html
    assert '0 / 13' in html and '8 / 8' in html and '10 / 13' in html
    assert {'../docs/protein1041_results.md','protein1041_verification.json'}<=links
    assert 'undefined' in html and '97.5%' in html
    assert all(r['winner'] in html for r in rows)
    assert '3 of 13' in html


def test_reviewed_versions():
    def read(name):
        return json.loads((board.ROOT/name).read_text())
    assert board.PINS[1038]==read('citrate1038_assessment.json')['summary_sha256']
    for study,stem in [(1039,'growth'),(1040,'division'),(1041,'protein'),(1042,'division')]:
        review = read(f'{stem}{study}_verification.json')
        assert review['study']==study
        assert board.PINS[study]==review['score' if study==1041 else 'scores']
