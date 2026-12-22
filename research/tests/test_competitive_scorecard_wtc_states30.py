from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


def test_differentiated_state_rows_keep_candidate_information_and_near_ties():
    from competitive_scorecard import build

    rows = {r['id']: r for r in build(ROOT/'results')['tasks']}
    for cell, n, error in [('cm', 57, .033629), ('npc', 48, .017415)]:
        direct = rows[f'wtc30_{cell}_direct_detection']
        assert direct['population']['interventions'] == n
        assert direct['model_score'] == pytest.approx(error, abs=.000001)
        assert direct['best_comparator'] == 'target_specific_ratio'
        assert direct['comparators']['complete_loss'] > direct['model_score']
        interval = direct['paired_target_bootstrap']['comparisons']['target_specific_ratio']['interval']
        assert interval[0] < 0 < interval[1]
        assert rows[f'wtc30_{cell}_hybrid']['gain'] < 0
        assert rows[f'wtc30_{cell}_source_mae']['comparators']['unchanged'] < rows[f'wtc30_{cell}_source_mae']['model_score']
        out = rows[f'wtc30_{cell}_held_intervention']
        assert out['gain'] == 0 and out['population']['genes'] == 16863
    assert rows['wtc30_cm_source_association']['comparators']['unchanged'] == 0
