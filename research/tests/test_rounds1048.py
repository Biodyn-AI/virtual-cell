import math
import csv
import gzip
import io
import json
from html.parser import HTMLParser
from scripts import rounds1048 as board


def test_history_and_controls_are_separate_competitions():
    primary = board.records(include_protein=False)
    assert len(primary)==3+2+3+3
    assert [r['panel'] for r in primary if r['core'] and r['matched']['gain']>0]==['SRI','Pittsburgh']
    for r in primary:
        assert r['matched']['gain']<=r['history']['gain']+1.e-12
        if r['core']:
            assert r['matched']['lower']<0
        for key in ('matched','history','previous'):
            x = r[key]
            assert x['lower']<=x['upper']
            assert math.isclose(x['pct'],100*(1-r['error']/x['error']),abs_tol=1.e-9)
    first,second = [r for r in primary if r['panel']=='Clemson 20×']
    for r in (first,second):
        assert r['history']['gain']>0 and r['matched']['gain']<0 and r['public']['gain']>0
    assert first['core'] and not second['core']
    assert second['error']<first['error'] and second['matched']['error']<first['matched']['error']


def test_flags_require_omissions_and_lower_bound():
    assert not board.credible({'gain':.1,'lower':.03,'worst':0.})
    assert not board.credible({'gain':.1,'lower':-.01,'worst':.03})
    assert board.credible({'gain':.1,'lower':.02,'worst':.03})


def test_offline_summary_keeps_every_comparison():
    rows = board.records(include_protein=False)
    class Check(HTMLParser):
        def __init__(self):
            super().__init__()
            self.items = []
        def handle_starttag(self,tag,attrs):
            if tag=='details':
                self.items.append(dict(attrs)['data-kind'])
    doc = board.render(rows)
    parser = Check()
    parser.feed(doc)
    assert parser.items.count('core')==7
    assert parser.items.count('extra')==4
    assert '2/7' in doc and '0/7' in doc and '2/2' in doc
    assert 'rotated1046' in doc and 'switch1047' in doc
    table = list(csv.DictReader(io.StringIO(board.csv_text(rows))))
    assert len(table)==44
    for r in table:
        assert math.isclose(float(r['gain']),float(r['rival_error'])-float(r['error']),abs_tol=1.e-12)
        assert len(r['sha256'])==64


def test_complete_core_matches_saved_data_and_keeps_followups_out_of_denominator():
    rows = board.records(followups=True)
    core = [r for r in rows if r['core']]
    assert len(core)==13 and len({r['task'] for r in core})==4
    assert len([r for r in core if 'public' in r])==8
    assert len([r for r in rows if r['study']==1052])==4
    chosen = [r for r in rows if 'exploratory' in r['task']]
    assert len(chosen)==2 and all(r['study']==1052 for r in chosen)
    for r in chosen:
        assert r['matched']['gain']>0 and r['matched']['lower']<0
        assert r['matched']['worst']>0 and r['expanded']['worst']>0
        assert r['previous']['gain']>r['matched']['gain']
    assert len([r for r in rows if r['study']==1060])==3
    assert len([r for r in rows if r['study']==1057])==2
    assert len([r for r in rows if r['study']==1058])==3
    division = [r for r in rows if r['study']==1062]
    assert len(division)==3
    assert all(r['previous']['winner']=='link1058' and r['history']['reference']=='history1058'
               for r in division)
    clemson = next(r for r in division if r['panel']=='Clemson 20×')
    assert clemson['matched']['winner']=='cadence1062_pooled'
    assert clemson['matched']['gain']<0<clemson['history']['gain']
    assert len([r for r in rows if r['study']==1059])==6
    latest = [r for r in rows if r['study']==1063]
    assert len(latest)==2
    for r in latest:
        assert r['matched']['gain']<0<r['history']['gain']
        assert r['previous']['winner']=='unshrunk1052'
        assert r['previous']['lower']<0 and r['matched']['upper']<0
    for r in rows:
        if r['study']==1059:
            assert r['matched']['gain']<0<r['public']['lower']
        if 'history' in r:
            assert r['matched']['gain']<=r['history']['gain']+1.e-12
    assert all(r['matched']['gain']<0 for r in rows if r['study']==1057)
    doc = board.render(rows)
    assert doc.count('data-kind="core"')==13
    assert doc.count('data-kind="extra"')==len(rows)-13-doc.count('data-kind="rna"')
    assert '8/8' in doc and '2/13' in doc and '0/13' in doc
    table = list(csv.DictReader(io.StringIO(board.csv_text(rows))))
    assert len([r for r in table if r['core']=='True'])==52
    for r in table:
        assert float(r['lower'])<=float(r['upper'])
        assert math.isclose(float(r['pct']),100*float(r['gain'])/float(r['rival_error']),abs_tol=1.e-12)


def test_supplemental_rna_uses_primary_panels_and_original_absolute_intervals():
    fields = {
        1050: ('combined','unchanged','wider','parent'),
        1053: ('local','1053.flat','union','early'),
        1061: ('local','1061.flat','union','mixture'),
        1065: ('transfer','1065.flat','wider','shared','previous'),
        1067: ('transfer','1067.flat','wider','calibrated','previous'),
    }
    keys = ('matched','flat','expanded','previous','history')
    for number,refs in fields.items():
        assert board.rna_references(number)==dict(zip(keys,refs))
    rows = board.records(include_protein=False,followups=True)
    rna = [r for r in rows if 'flat' in r]
    assert set(board.RNA_ROUNDS)>={1050,1053,1061,1065,1067}
    assert len(rna)==4*len(board.RNA_ROUNDS)
    for number in board.RNA_ROUNDS:
        group = [r for r in rna if r['study']==number]
        assert {r['panel'] for r in group}=={f'{lab} · {genes}' for lab in ('Kiselev','Weizmann')
                                            for genes in ('coding','modeled')}
        with gzip.open(board.ROOT/group[0]['source']) as f:
            panels = json.load(f)['panels']
        for r in group:
            assert not r['core']
            key = r['panel'].replace('Kiselev','GSE69822').replace(' · ','_')
            for role,ref in zip(keys,fields[number]):
                contrast = panels[key][ref]
                assert r['error']==contrast['loss']
                assert r[role]['winner']==contrast['winner']
                assert r[role]['error']==contrast['rival_loss']
                assert r[role]['lower']==contrast['lower_97_5']
                assert r[role]['upper']==contrast['upper_97_5']
                assert r[role]['worst']==min(contrast['omissions'])
    doc = board.render(rows)
    assert doc.count('data-kind="rna"')==len(rna)
    assert 'vs no change' in doc and 'trajectory1064_eligibility.md' in doc
    assert '2/7' in doc and '0/7' in doc and '2/2' in doc
    table = list(csv.DictReader(io.StringIO(board.csv_text(rows))))
    assert len([r for r in table if r['comparison']=='flat'])==len(rna)


def test_latest_panels_retain_all_sites_and_distinguish_public_from_full():
    rows = board.records(followups=True)
    latest = {n:[r for r in rows if r['study']==n] for n in (1067,1068,1070,1071,1072)}
    assert [len(v) for v in latest.values()]==[4,3,6,2,3]
    assert all(not r['core'] and r['matched']['gain']<0 for group in latest.values() for r in group)
    assert all(board.credible(r['flat']) for r in latest[1067])
    assert all(r['previous']['winner']=='context1059' and r['previous']['worst']>0
               and board.credible(r['public']) for r in latest[1070])
    assert sum(board.credible(r['previous']) for r in latest[1070])==1
    division = {r['panel']:r for r in latest[1068]}
    assert division['Clemson 10×']['public']['gain']<0
    for k in ('Clemson 20×','Granada'):
        assert division[k]['previous']['winner']=='cadence1062'
        assert division[k]['previous']['gain']>0 and division[k]['public']['gain']>0
    assert all(r['previous']['winner']=='uniform1057' for r in latest[1071])
    assert all(r['previous']['winner']=='robust1060' and r['previous']['gain']>0 for r in latest[1072])
    assert sum(r['conventional']['gain']>0 for r in latest[1072])==2
    assert sum(r['history']['gain']>0 for r in latest[1072])==1
    active = [r for r in rows if board.is_latest(r)]
    assert len(active)==13 and all('previous' in r and not r['core'] for r in active)
    assert sum(r['previous']['gain']>0 for r in active)==12
    assert sum(board.credible(r['previous']) for r in active)==1
    assert all(board.credible(r['public']) for r in active if 'public' in r)
    view = board.render(rows)
    assert view.index('Latest four studies')<view.index('Initial four studies')
    assert view.count('data-latest="yes"')==13
    assert '12/13' in view and '1/13' in view
