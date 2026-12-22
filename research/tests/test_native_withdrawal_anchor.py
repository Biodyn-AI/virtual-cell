from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_native_correction_respects_observed_start_and_simple_decay():
    from score_native_withdrawal_anchor import anchored_forecasts
    from predict_tgfb_withdrawal import measured_response

    assert anchored_forecasts(-1, 2, 2, 0)['with_native_change'] == -1
    native_relaxation = measured_response(2, 4, 2)
    only_decay = anchored_forecasts(-1, 2, native_relaxation, 4)
    assert only_decay['with_native_change'] == pytest.approx(only_decay['measured_two_day'])
    deviation = anchored_forecasts(-1, 2, native_relaxation + .25, 4)
    assert deviation['with_native_change'] - only_decay['measured_two_day'] == pytest.approx(.25)


def test_same_start_as_native_reproduces_native_trajectory():
    from score_native_withdrawal_anchor import anchored_forecasts

    assert anchored_forecasts(.75, .75, -.2, 3)['with_native_change'] == pytest.approx(-.2)


def test_each_study_uses_its_own_assayed_native_genes_and_available_control():
    from predict_tgfb_withdrawal import read_json
    from score_native_withdrawal_anchor import review
    from statistics import mean

    directory = Path(__file__).resolve().parents[1] / 'results'
    report = review(directory)
    assert report['Jain']['panel_sizes']['13']['6'] == 7
    assert report['Johnson']['panel_sizes']['4']['2'] == 87
    measured = read_json(directory / 'tgfb_withdrawal.json.gz')['sensitivity']['Johnson_available_seed']
    observations = measured['treatment_only']['records']['4']['2']
    starts = measured['induction']['records']['4']['0']
    expected = mean(abs(v['observed'] - starts[g]['observed']) for g, v in observations.items())
    assert report['Johnson']['clock_mae']['4']['2']['persistence'] == pytest.approx(expected)
