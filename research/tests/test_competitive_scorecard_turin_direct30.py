import gzip
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


def load(name):
    return json.loads(gzip.decompress((ROOT / 'results' / name).read_bytes()))


def test_turin_rows_keep_exact_target_uncertainty_and_shared_batch_controls():
    from competitive_scorecard_turin_direct30 import add_rows

    rows = {}

    def add(identifier, endpoint, units, values, model, population, inputs, fit, evaluation, files, metric):
        rows[identifier] = dict(model=model, values=values)
        return rows[identifier]

    add_rows(load, add)
    assert len(rows) == 4
    overlap = rows['turin_direct30_day0_overlap']
    assert overlap['population_counts'] == dict(
        targets=2, treated_cells=1212, unique_controls=149, matched_batches=['n4']
    )
    assert overlap['paired_target_bootstrap']['comparisons']['unchanged']['resamples'] == 4
    assert rows['turin_direct30_primed_all']['population_counts']['unique_controls'] == 274
    assert rows['turin_direct30_day0_all']['best_point_estimate']['method'] == 'unchanged'


def test_turin_scorecard_rejects_a_different_bank():
    from competitive_scorecard_turin_direct30 import add_rows

    def wrong(name):
        value = load(name)
        if name.endswith('_scores.json.gz'):
            value['forecast_sha256'] = 'other'
        return value

    with pytest.raises(ValueError, match='forecast'):
        add_rows(wrong, lambda *args: {})
