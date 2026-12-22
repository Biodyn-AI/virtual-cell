from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_mask_applies_to_all_targets_and_preserves_other_coordinates():
    from competitive_wtc_transfer30_alias import masked_error

    original = np.array([[1.0, 3.0, 10.0], [2.0, 4.0, 20.0]])
    prediction = np.array([[3.0, 0.0, 8.0], [4.0, 0.0, 24.0]])
    absolute = np.abs(original - prediction)
    before = absolute.mean(axis=1)
    after, removed = masked_error(original, prediction, ['X', 'BEX3', 'Y'], before)
    np.testing.assert_array_equal(after, [2.0, 3.0])
    np.testing.assert_array_equal(removed, [3.0, 4.0])
    with pytest.raises(ValueError, match='once'):
        masked_error(original, prediction, ['BEX3', 'BEX3', 'Y'], before)
    with pytest.raises(ValueError, match='original'):
        masked_error(original, prediction, ['X', 'BEX3', 'Y'], np.array([0.0, 0.0]))


def test_frozen_alias_rescore_preserves_target_population_and_competitor_conclusions():
    import gzip, json

    root = Path(__file__).resolve().parents[1] / 'results'
    with gzip.open(root / 'competitive_wtc_transfer30_reserved_alias_scores.json.gz') as stream:
        verified = json.load(stream)
    assert verified['source_roster']['own_target_columns'] == 0
    assert verified['source_roster']['scored_state_genes'] == dict(cm=18014, npc=18014, pilot=18014)
    for phase, states in verified['panels'].items():
        for state, record in states.items():
            with gzip.open(
                root / f'competitive_wtc_transfer30_{phase}_{state}_scores.json.gz'
            ) as stream:
                prior = json.load(stream)
            assert (
                record['targets'] == prior['targets'] and record['genes'] == prior['genes'] - 1 == 18001
            )
            assert record['strongest'] == min(
                (m for m in prior['methods'] if m != 'pooled_resampled'),
                key=lambda m: prior['methods'][m]['mae'],
            )
            assert record['positive_lower_vs_all'] == (state == 'npc')
            assert record['methods']['zero']['ci95'][0] > 0
            for name, est in record['methods'].items():
                assert np.isclose(
                    est['mae'],
                    (prior['methods'][name]['mae'] * 18002 - est['excluded_feature_mae']) / 18001,
                    atol=1e-13,
                    rtol=0,
                )
