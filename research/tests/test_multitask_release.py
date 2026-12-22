from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from multitask_release_verify import axis, compare_metric, donor_mae, trace_error


def test_axis_rejects_reordering_duplicate_and_silent_truncation():
    expected = ['a', 'b', 'c']
    axis(expected, np.array(expected), 'sample')
    for bad in (['b', 'a', 'c'], ['a', 'b'], ['a', 'a', 'c']):
        with pytest.raises(ValueError):
            axis(expected, bad, 'sample')
    with pytest.raises(ValueError):
        axis(['a', 'a'], ['a', 'a'], 'sample')


def test_donor_weight_and_missingness_and_equal_metabolite_weights():
    actual = np.array([[0, np.nan], [1, 0]], dtype=float)
    estimated = np.array([[1, 800], [0, 0]])
    assert donor_mae(estimated, actual, np.ones(2)) == 0.75
    with pytest.raises(ValueError):
        donor_mae(estimated.astype(float) * np.nan, actual, np.ones(2))
    truth = np.array([[1., 0, .2, .8], [0, 1, .2, .8], [1, 0, .2, .8]])
    yhat = truth.copy()
    yhat[:, :2] = [1, 0]
    assert trace_error(yhat, truth, ['A', 'A', 'B'], (2, 2)) == .125
    with pytest.raises(ValueError):
        compare_metric(.5, .5001, 'misreported entry')


def test_review_checks_members_before_reading_any_prediction(tmp_path):
    import hashlib
    import json
    from zipfile import ZipFile
    from multitask_release_verify import Review

    archive = tmp_path / 'review.pyz'
    with ZipFile(archive, 'w') as stream:
        stream.writestr('cohort.tsv', 'modified sample')
        manifest = {'cohort.tsv': hashlib.sha256(b'original sample').hexdigest()}
        stream.writestr('manifest.json', json.dumps(manifest))
    with pytest.raises(ValueError, match='Checksum failed for cohort.tsv'):
        Review(archive)
