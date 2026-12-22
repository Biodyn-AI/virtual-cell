import gzip
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


def load(name):
    return json.loads(gzip.decompress((ROOT / 'results' / name).read_bytes()))


def test_three_disjoint_feng_repeats_report_both_metrics_and_their_distinct_gates():
    from competitive_scorecard_feng30 import add_rows

    rows = {}

    def add(key, endpoint, units, scores, model, population, inputs, fit, evaluation, sources, metric):
        rows[key] = dict(scores=scores, model=model, metric=metric)
        return rows[key]

    add_rows(load, add)
    assert len(rows) == 6
    assert all(not row['joint_superiority']['passed'] for row in rows.values())
    original = rows['feng_denoise30_mae']
    assert original['forecast_population']['observed'] == 374
    assert rows['feng_expand30_association']['training_size']['passed']
    final = rows['feng_median30_mae']
    assert final['best_point_estimate']['method'] == 'median_blend'
    assert final['joint_superiority']['by_comparator']['receiving_median']
    assert not final['joint_superiority']['by_comparator']['mean_blend']
    assert rows['feng_median30_association']['reference_centered']['median_blend'] == pytest.approx(
        0.0203031721
    )


def test_feng_scorecard_rejects_a_forecast_bank_that_differs_from_the_scoring_receipt():
    from competitive_scorecard_feng30 import add_rows

    def altered(name):
        record = load(name)
        if name == 'competitive_feng_denoise30_frozen.json.gz':
            record['bank_sha256'] = 'wrong'
        return record

    with pytest.raises(ValueError, match='bank'):
        add_rows(altered, lambda *args: {})
