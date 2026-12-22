import csv
from collections import Counter
import math
from scripts import systems_round949 as previous, systems_round954 as m


def test_all_panels_and_reference_groups_are_identifiable():
    rows = list(csv.DictReader(m.render().splitlines()))
    assert len(rows)==len({(r['study'],r['panel'],r['scope'],r['pool']) for r in rows})==108
    assert Counter(int(r['study']) for r in rows)=={954:24,955:12,956:48,957:24}
    for pool in ('all','previous field'):
        assert Counter(r['task'] for r in rows if r['pool']==pool)=={
            'Division':6,'Growth':8,'CD4':6,'Citrate':3}
    for row in rows:
        assert row['winner'] and row['nominee']
        assert math.isclose(float(row['gain_percent']),100*float(row['gain'])/float(row['best_rival_error']))
        assert float(row['lower_gain'])<=float(row['upper_gain'])


def test_reference_groups_compare_identical_forecasts():
    rows = m.report()
    for r in rows:
        same = [s for s in rows if all(s[k]==r[k] for k in ('study','panel','scope'))]
        assert len(same)==(6 if r['task']=='Growth' else 4)
        assert {s['nominee_error'] for s in same}=={r['nominee_error']}
        by_pool = {s['pool']:s for s in same}
        assert by_pool['all']['best_rival_error']<=r['best_rival_error']+1.e-14
        assert by_pool['all']['nominee']==r['nominee']
    assert {r['pool'] for r in rows if r['task']=='Growth'}=={
        'all','previous field','matched','individuals','NCI','previous nominee'}


def test_preserve_every_previous_nominee_and_competing_minimum():
    def key(r):
        return r['task'],r['panel'],r['scope']
    prior = {key(r):r for r in previous.report() if r['pool']=='all'}
    for r in m.report():
        if r['pool']=='previous nominee':
            earlier = prior[key(r)]
            assert r['winner']==earlier['nominee']
            assert math.isclose(r['best_rival_error'],earlier['nominee_error'],abs_tol=1.e-13)
        if r['pool']=='previous field':
            earlier = prior[key(r)]
            assert math.isclose(r['best_rival_error'],min(earlier['nominee_error'],earlier['best_rival_error']),
                                abs_tol=1.e-13)
