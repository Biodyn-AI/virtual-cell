from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_bootstrap_comparisons_favor_a_lower_measurement_error():
    from competitive_scorecard_wtc_sampling30 import paired

    methods = {
        'resampled': {'per_target_mae': {'B': 1.0, 'A': 2.0}},
        'other': {'per_target_mae': {'A': 3.0, 'B': 0.5}},
    }
    row = paired(methods, ['A', 'B'])['comparisons']['other']
    assert np.isclose(row['gain'], 0.25)
    assert row['wins'] == 1 and row['ties'] == 0
    assert row['gain_95_interval'] == [-0.5, 1.0]


def test_estimation_rows_carry_prospective_and_retrospective_panels():
    import gzip
    import json
    from competitive_scorecard import compare
    from competitive_scorecard_wtc_sampling30 import add_rows

    root = Path(__file__).resolve().parents[1] / 'results'
    rows = {}

    def load(name):
        raw = (root / name).read_bytes()
        return json.loads(gzip.decompress(raw) if name.endswith('.gz') else raw)

    def add(key, endpoint, units, scores, model, population, access, fit, evaluation, files):
        rows[key] = {
            'population': population,
            'access': access,
            'evaluation': evaluation,
            **compare('MAE', scores[model], {m: x for m, x in scores.items() if m != model}),
        }
        return rows[key]

    add_rows(load, add)
    assert len(rows) == 12
    pilot, cm, npc = [rows['wtc_sampling30_' + s] for s in ('h1_depth', 'cm', 'npc')]
    assert pilot['gain'] > 0 and cm['gain'] < 0 and npc['gain'] < 0
    assert (cm['population']['interventions'], npc['population']['interventions']) == (57, 48)
    assert cm['best_comparator'] == 'unchanged' and npc['best_comparator'] == 'fixed_zero_detection'
    assert rows['wtc_sampling30_reserved_cm']['alias_sensitivity']['gene_count'] == 18001
    assert rows['wtc_sampling30_reserved_npc']['alias_sensitivity']['primary']['positive_lower_vs_all']
    assert rows['wtc_sampling30_reserved_cm']['population']['interventions'] == 13
    assert rows['wtc_sampling30_reserved_npc']['population']['interventions'] == 10
    assert 'retrospective' in rows['wtc_sampling30_pooled_cm']['evaluation'].lower()
    assert 'distinct' in rows['wtc_sampling30_reserved_cm']['evaluation'].lower()
    assert all('number' in r['access'] and len(r['forecast_sha256']) > 0 for r in rows.values())
