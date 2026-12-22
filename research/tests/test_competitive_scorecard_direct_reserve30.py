import gzip, json
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


def test_direct_reserve_scorecard_loses_to_distinct_active_baselines_and_reports_coverage():
    from competitive_scorecard_direct_reserve30 import add_rows

    def load(name):
        p = ROOT / 'results' / name
        return json.loads(gzip.decompress(p.read_bytes()) if name.endswith('.gz') else p.read_bytes())

    rows = []

    def add(*args):
        scores = args[3]
        model = args[4]
        best = min((m for m in scores if m != model), key=scores.get)
        row = {'id': args[0], 'best': best, 'mae': scores[model]}
        rows.append(row)
        return row

    add_rows(load, add)
    assert [r['best'] for r in rows] == ['target_specific_ratio', 'source_absolute_change']
    assert rows[0]['mae'] == pytest.approx(0.03062318278) and rows[1]['prediction_band']['covered'] == 7
    assert rows[0]['prediction_band']['n'] == 11 and rows[1]['prediction_band']['n'] == 8
