import copy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_extension_keeps_source_parameters_and_handles_absent_source_detection():
    from competitive_wtc_direct_reserve30 import extend_parameters
    from competitive_wtc_states30 import RETAINED

    old = {
        'retention': 0.1,
        'simple_ratio': 0.25,
        'target_rates': {'old': 0.1},
        'target_ratios': {'old': 0.4},
    }
    snapshot = copy.deepcopy(old)
    grid = np.array([RETAINED, np.zeros(len(RETAINED))])
    model, fallback = extend_parameters(old, ['new', 'absent'], grid, np.array([0.35, 0.1]))
    assert old == snapshot and model['retention'] == old['retention']
    assert model['target_rates'] == {'old': 0.1, 'new': 0.35, 'absent': 0.1}
    assert model['target_ratios'] == {'old': 0.4, 'new': 0.35, 'absent': 0.25}
    assert fallback == ['absent']
    with pytest.raises(ValueError, match='overlap'):
        extend_parameters(old, ['old'], grid[:1], np.array([0.18]))


def test_finite_sample_90_percent_order_and_physically_bounded_forecast():
    from competitive_wtc_direct_reserve30 import band, radius

    errors = np.arange(1, 11, dtype=float) / 100
    assert radius(errors) == pytest.approx(0.10)
    low, high = band(np.array([0.02, 0.98]), 0.10)
    np.testing.assert_allclose(low, [0, 0.88])
    np.testing.assert_allclose(high, [0.12, 1])
    with pytest.raises(ValueError):
        radius(np.array([]))


def test_existing_named_cli_attaches_state_bands_for_an_extended_model(tmp_path, capsys):
    import json
    from competitive_crispri import dump
    from competitive_wtc_states30_detection import forecast

    model = {
        'h1_retention': 0.2,
        'retention': 0.1,
        'responding': 1.0,
        'mixed_retention': 0.1,
        'simple_ratio': 0.25,
        'target_rates': {'X': 0.2},
        'target_ratios': {'X': 0.4},
        'source_detection': {'X': {'control': 0.5, 'treated': 0.2}},
    }
    p = tmp_path / 'frozen.json.gz'
    dump(p, {'model': model, 'calibration': {'cm': {'radius': 0.08, 'n': 57}}})
    forecast(p, 'X', [1, 1], state='cm')
    row = json.loads(capsys.readouterr().out)
    assert row['estimates']['target_specific_thinning'] == pytest.approx(0.1)
    assert row['estimates']['source_absolute_change'] == pytest.approx(0.2)
    assert row['prediction_interval_90']['bounds'] == pytest.approx([0.02, 0.18])
    assert row['prediction_interval_90']['calibration_targets'] == 57


def test_alias_recode_requires_actual_guide_and_never_collapses_another_intervention():
    from competitive_wtc_direct_reserve30_alias import relabel

    np.testing.assert_array_equal(
        relabel(['NGFRAP1', 'NT', 'X'], 'NGFRAP1', 'BEX3'), ['BEX3', 'NT', 'X']
    )
    with pytest.raises(ValueError):
        relabel(['NGFRAP1', 'BEX3', 'NT'], 'NGFRAP1', 'BEX3')


def test_named_historical_guide_and_canonical_symbol_query_the_same_rate(tmp_path, capsys):
    import json
    from competitive_crispri import dump
    from competitive_wtc_states30_detection import forecast

    model = {
        'h1_retention': 0.2,
        'retention': 0.1,
        'responding': 1.0,
        'mixed_retention': 0.1,
        'simple_ratio': 0.25,
        'target_rates': {'BEX3': 0.2},
        'target_ratios': {'BEX3': 0.4},
        'aliases': {'NGFRAP1': 'BEX3'},
    }
    p = tmp_path / 'frozen.json.gz'
    dump(p, {'model': model})
    forecast(p, 'NGFRAP1', [5, 2, 1])
    first = json.loads(capsys.readouterr().out)
    forecast(p, 'BEX3', [5, 2, 1])
    second = json.loads(capsys.readouterr().out)
    assert first['canonical_target'] == 'BEX3' and first['estimates'] == second['estimates']
