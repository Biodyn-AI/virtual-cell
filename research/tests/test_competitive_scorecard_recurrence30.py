import gzip
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


def test_pilot_forecasts_keep_the_held_state_out_and_match_the_scored_comparator():
    from competitive_scorecard_recurrence30 import add_rows

    rows = []

    def load(name):
        return json.loads(gzip.decompress((ROOT / 'results' / name).read_bytes()))

    def add(*args):
        scores, model = args[3:5]
        best = min((k for k in scores if k != model), key=scores.get)
        row = {
            'id': args[0],
            'model_score': scores[model],
            'best_comparator': best,
            'gain': scores[best] - scores[model],
        }
        rows.append(row)
        return row

    add_rows(load, add)
    assert len(rows) == 3
    mapped = {r['id'].split('_')[-1]: r for r in rows}
    assert mapped['stem']['gain'] < 0
    assert mapped['cm']['gain'] == pytest.approx(0.00019540929)
    assert mapped['npc']['gain'] == pytest.approx(0.00018415158)
    assert mapped['npc']['paired_target_bootstrap']['gain_95_interval'][0] > 0
    assert mapped['npc']['external_calibration_states'] == ['cm', 'stem']


def test_pilot_forecast_refuses_a_receiving_state_used_for_fitting():
    from competitive_scorecard_recurrence30 import add_rows

    def load(name):
        record = json.loads(gzip.decompress((ROOT / 'results' / name).read_bytes()))
        if name.endswith('_forecasts.json.gz'):
            record['trained']['cm']['trained_states'] = ['cm', 'npc']
        return record

    with pytest.raises(ValueError, match='calibration'):
        add_rows(load, lambda *args: {})
