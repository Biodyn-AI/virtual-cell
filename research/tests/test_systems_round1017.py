"""Reconcile each division comparison against the independently read scores."""
import csv
import io
import json

import pytest

from scripts import systems_round1011 as earlier
from scripts import systems_round1017 as report


def test_separate_pins_and_complete_csv(tmp_path):
    assert 'division_robust_issued.json' not in earlier.PINS
    name = 'division_robust_scores.json'
    (tmp_path/('systems_'+name)).write_bytes(b'{}')
    with pytest.raises(ValueError,match='digest'):
        report.source(name,tmp_path)
    rows = list(report.comparisons())
    assert len(rows)==3096
    assert list(csv.reader(io.StringIO(report.table(rows))))==[
        list(rows[0]),*[list(map(str,r.values())) for r in rows]]


def test_each_issued_control_and_paired_interval():
    names = json.loads((earlier.ROOT/'systems_division_robust_issued.json').read_text())['names']
    scores = json.loads((earlier.ROOT/'systems_division_robust_scores.json').read_text())
    assert len(set(names))==len(names)==11 and names[-1]=='robust_joint'
    indexed = {(r['panel'],r['scope'],r['comparison']):r for r in report.comparisons()}
    assert len(indexed)==3096
    for site,scopes in scores['panels'].items():
        for scope,panel in scopes.items():
            main = site!='Clemson10' and scope=='all'
            own = set()
            for key,score in panel['comparisons'].items():
                row = indexed[site,scope,key]
                assert row['study']==1017 and row['nominee']==names[-1]
                assert row['draws']==panel['draws'] and row['winner']==score['winner']
                assert row['nominee_error']==panel['nominee']
                assert row['best_rival_error']==score['brier']
                assert row['gain']==score['gain'] and row['gain_percent']==score['pct']
                assert [row['min_omit'],row['max_omit']]==score['omission']
                assert row['undefined']==score['undefined']
                assert (row['panel_role']=='primary')==main
                if row['kind']=='Controls':
                    own.add(key)
                if key=='full':
                    assert row['view']==('Full field' if main else 'Sensitivity')
                    assert row['competitors']==116403 and row['rank']==panel['rank']
                if key in ('history1015','public','refits'):
                    assert row['selection']=='reselected'
                    assert row['competitors']=={'history1015':111157,'public':2,'refits':3}[key]
                    assert row['kind']=={'history1015':'Previous field','public':'Public benchmarks',
                                         'refits':'Comparable inputs'}[key]
                for level in ('95','975','99375'):
                    for i,side in enumerate(('lower','upper')):
                        assert row[side+level]==score['absolute'][level][i]
                        pct = score['relative'][level][i] if score['relative'] else ''
                        assert row[side+level+'_pct']==pct
            assert own=={'assignment',*names[:-1]}
