"""Cross-check the status report using the primary schedules in both comparison files."""
import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def panels():
    rows = []
    for tag in (1011,1017):
        with (ROOT/f'results/systems_round{tag}.csv').open() as stream:
            rows.extend(csv.DictReader(stream))
    assert len(rows)==14226
    return rows


def test_all_primary_scores_and_signed_intervals_appear_in_report():
    report = (ROOT/'docs/systems_round1011_results.md').read_text()
    table = [line for line in report.splitlines() if line.startswith('| 10')]
    rows = panels()
    full = [r for r in rows if r['view']=='Full field']
    public = {(r['study'],r['panel']):r for r in rows if r['view']=='Public benchmarks'}
    assert len(table)==len(full)==17 and len(public)==12
    assert len({(r['task'],r['panel']) for r in full})==13
    for line,row in zip(table,full):
        cols = [s.strip() for s in line.strip('|').split('|')]
        assert cols[0]==row['study'] and float(cols[2])==pytest.approx(float(row['nominee_error']),rel=1.e-6)
        for ref,start in [(row,3),(public.get((row['study'],row['panel'])),5)]:
            if ref is None:
                assert cols[start:]==['—','—']
                continue
            assert ref['schedule_role']=='main' and ref['panel_role']=='primary'
            assert float(cols[start].replace('%',''))==pytest.approx(float(ref['gain_percent']),abs=.00051)
            delta,lo,hi = (float(ref[k]) for k in ('gain','lower_gain','upper_gain'))
            assert cols[start+1]==f'{delta:+.4g} [{lo:+.4g}, {hi:+.4g}]'
            assert (hi<0 if start==3 else lo>0)


def test_one_retrospective_record_among_thirteen_panels():
    with (ROOT/'results/systems_progress1010.csv').open() as stream:
        old = {}
        for r in csv.DictReader(stream):
            old[r['panel']] = min(old.get(r['panel'],float('inf')),float(r['nominee_error']),
                                  float(r['best_rival_error']))
    latest = old.copy()
    for r in panels():
        if r['view']=='Full field':
            latest[r['panel']] = min(latest[r['panel']],float(r['nominee_error']),float(r['best_rival_error']))
    assert [k for k in old if old[k]-latest[k]>1.e-12]==['Clemson20']
    assert 100*(1-latest['Clemson20']/old['Clemson20'])==pytest.approx(.37172,abs=1.e-5)


def test_high_reading_repeat_is_a_separate_endpoint():
    with (ROOT/'results/systems_growth_repeats_scores.json').open() as stream:
        s = json.load(stream)
    assert len(s['panels'])==4
    for group,n,observed,reduction in [('FF_high',1047,79,63.28),('FG_high',340,76,50.32)]:
        row = s['panels'][group]
        assert row['schedules']==n and row['observed_rate']==pytest.approx(observed/n)
        q = row['mae']
        assert 100*(1-q['loss']/q['groups']['raw']['loss'])==pytest.approx(reduction,abs=.005)
        assert q['groups']['raw']['ci']['0.99375'][0]>0
    assert all(r[k]['groups']['all']['gain']<0 for r in s['panels'].values() for k in ('mae','brier'))
