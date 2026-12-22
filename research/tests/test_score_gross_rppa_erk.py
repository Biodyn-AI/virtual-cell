import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import score_gross_rppa_erk as scorer


def matrix(*, duplicate=False, value=None):
    # Mixed column order and an unused nonnumeric feature make positional scoring fail.
    labels = ['antibody', 'ctrl_0', 'PBS_48', 'EGF_4', 'EGF_48', 'PBS_24',
              'PBS_4', 'EGF_8', 'EGF_24', 'PBS_8', 'EGF_1', 'PBS_1']
    level = {f'PBS_{time}': -1 for time in scorer.HOURS}
    level.update({f'EGF_{time}': -1+effect for time, effect in
                  zip(scorer.HOURS, (1, 2, 0, -1, -2))})
    if value is not None:
        level['EGF_8'] = value
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator='\n')
    writer.writerow(labels)
    writer.writerow(['p44-42-MAPK', *(['ignored'] * (len(labels)-1))])
    for _ in range(1 + int(duplicate)):
        writer.writerow([scorer.TARGET, *[level.get(key, 'unused') for key in labels[1:]]])
    return buffer.getvalue()


def test_named_same_time_differences_and_no_other_assays():
    assert scorer.observed_contrasts(matrix()) == [1, 2, 0, -1, -2]


@pytest.mark.parametrize('body', [
    lambda: matrix(duplicate=True),
    lambda: matrix(value='NaN'), lambda: matrix(value='inf'),
    lambda: matrix().replace('PBS_1\n', 'PBS_2\n'),
    lambda: matrix().replace('EGF_48,', 'EGF_24,'),
    lambda: matrix().replace(scorer.TARGET, 'similar_but_other'),
])
def test_ambiguous_or_unscorable_matrix_fails(body):
    with pytest.raises(ValueError):
        scorer.observed_contrasts(body())


def test_point_and_equal_time_absolute_error():
    observed = [1., 2., 0., -1., -2.]
    predicted = [1., 1., 0., 1., -1.]
    bounds = [[x-1, x+1] for x in predicted]
    assessment = scorer.compare(observed, predicted, bounds)
    assert assessment['mae_log2'] == pytest.approx(0.8)
    assert assessment['no_change_mae_log2'] == pytest.approx(1.2)
    assert assessment['improvement_over_no_change_log2'] == pytest.approx(0.4)
    points = assessment['timepoints']
    assert [p['direction_agrees'] for p in points] == [True, True, True, False, True]
    assert [p['in_conditional_envelope'] for p in points] == [True, True, True, False, True]
    assert [p['observed_fold'] for p in points] == [2., 4., 1., 0.5, 0.25]


@pytest.mark.parametrize('test_log2,test_range', [
    (1, [1.5, 2]), (1., [1.2, .8]), (math.nan, [.5, 2]),
    (1., [-math.inf, 2]), (1., [.5, math.inf])])
def test_nonfinite_or_inconsistent_forecast_fails(test_log2, test_range):
    with pytest.raises(ValueError):
        scorer.compare([1.]*5, [test_log2]*5, [test_range]*5)


def test_forecast_must_be_pinned_before_assay_reader_runs(monkeypatch):
    def denied(*args, **kwargs):
        pytest.fail('Assay accessed before forecast seal verification')

    monkeypatch.setattr(scorer, 'urlopen', denied)
    with pytest.raises(ValueError, match='Forecast checksum'):
        scorer.score_locked(b'invalid payload', '0'*64)


def test_forecast_order_and_baseline_are_explicit():
    doc = dict(time_hours=[0, *scorer.HOURS], log2_D_EGF_over_PBS=[0, 1, 2, 3, 4, 5],
               mono_recognition_outer_log2=dict(lower=[-1]*6, upper=[6]*6))
    assert scorer.forecast_points(doc) == ([1, 2, 3, 4, 5], [(-1, 6)]*5)
    doc['time_hours'].reverse()
    with pytest.raises(ValueError):
        scorer.forecast_points(doc)


def test_release_matrix_identity_checked_before_assay_is_decoded(monkeypatch):
    forecast = json.dumps(dict(time_hours=[0, *scorer.HOURS], log2_D_EGF_over_PBS=[0]*6,
                               mono_recognition_outer_log2=dict(lower=[-1]*6, upper=[1]*6))).encode()
    monkeypatch.setattr(scorer, 'urlopen', lambda *args, **kwargs: io.BytesIO(b'wrong matrix'))
    with pytest.raises(ValueError, match='matrix length or checksum'):
        scorer.score_locked(forecast, hashlib.sha256(forecast).hexdigest())
