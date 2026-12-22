import csv
from collections import Counter
import math
from scripts import systems_round938 as m


def test_all_panels_and_reference_groups_are_identifiable():
    rows = list(csv.DictReader(m.render().splitlines()))
    assert len(rows)==len({(r['study'],r['panel'],r['scope'],r['pool']) for r in rows})==88
    assert Counter(int(r['study']) for r in rows)=={
        938:12,939:6,940:8,942:12,943:12,944:12,945:6,946:8,947:12}
    assert [r['pool'] for r in rows].count('all')==52
    for row in rows:
        assert row['winner'] and row['nominee']
        assert math.isclose(float(row['gain_percent']),100*float(row['gain'])/float(row['best_rival_error']))
        assert float(row['lower_gain'])<=float(row['upper_gain'])


def test_same_division_probabilities_against_public_and_all_rivals():
    rows = [r for r in m.report() if r['task']=='Division']
    for r in rows:
        same = [s for s in rows if all(s[k]==r[k] for k in ('study','panel','scope'))]
        assert {s['pool'] for s in same}=={'all','public'}
        assert {s['nominee_error'] for s in same}=={r['nominee_error']}
        by_pool = {s['pool']:s for s in same}
        assert by_pool['all']['best_rival_error']<=by_pool['public']['best_rival_error']
