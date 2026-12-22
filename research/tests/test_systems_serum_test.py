"""Study 760 pipeline checks using mock serum values only."""
import json

import numpy as np
import pytest

from scripts import systems_serum_test as experiment


def test_training_only_scores_cover_disjoint_targets():
    g = np.repeat(np.arange(4), 12)
    raw = np.random.default_rng(760).uniform(size=(48,2,2,2))
    y, reference = experiment.answers(raw, g, .1)
    np.testing.assert_array_equal(y[:, 1], reference[:, 0])
    np.testing.assert_array_equal(y[:, 0], reference[:, 1])
    raw[g == 0, :, :, 1] = 100.
    other, _ = experiment.answers(raw, g, .1)
    np.testing.assert_array_equal(y[g == 0, 1], other[g == 0, 1])


def test_guarded_receipt_and_tamper(tmp_path):
    p = tmp_path/'saved'
    p.mkdir()
    (p/'first').write_text('first')
    (p/'second').write_text('second')
    record = experiment.inventory(p)
    experiment.verify(p, record)
    (p/'second').write_text('corrupt')
    with pytest.raises(ValueError):
        experiment.verify(p, record)
    (p/'second').write_text('second')
    with pytest.raises(ValueError):
        experiment.verify(p, {'../saved/first':record['first']})
    path = tmp_path/'note.json'
    pin = experiment.write(path, record)
    assert experiment.reader.receipt(path, pin) == record
    with pytest.raises(FileExistsError):
        experiment.write(path, record)
    path.write_text(json.dumps({}))
    with pytest.raises(ValueError):
        experiment.reader.receipt(path, pin)


def test_append_disallows_aliases_shape_drift_and_nonfinite():
    store = {}
    a = np.ones((8, 2))
    experiment.append(store, {'x':a}, a.shape)
    for extra in ({'x':a}, {'y':a[1:]}, {'y':a*np.nan}):
        with pytest.raises(ValueError):
            experiment.append(store, extra, a.shape)


def test_settings_and_frozen_scope():
    assert len(experiment.panels(False)) == 4
    assert len(experiment.panels(True)) == 2
    assert experiment.panels(False)['Trento_primary'] == ('Trento', .1)
    assert experiment.panels(False)['Karolinska_sensitivity'] == ('Karolinska', 1.)
    with pytest.raises(ValueError):
        experiment.families(['posterior','integrated','688.zero'])
    with pytest.raises(ValueError):
        experiment.families(['posterior']*161)


def test_loader_prohibits_traversal_and_redirection():
    for url in ('https://example.com/', 'http://ftp.ncbi.nlm.nih.gov/geo/x'):
        with pytest.raises(ValueError):
            experiment.fetch(url)
    with pytest.raises(ValueError):
        experiment.NoRedirect().redirect_request(None, None, 301, '', {}, 'https://example.com')


def test_only_authenticated_frozen_forecasts_can_be_scored(tmp_path):
    # A missing or unrecognized forecast receipt must fail before reading values.
    (tmp_path/'frozen.json').write_text('{}')
    with pytest.raises(ValueError):
        experiment.evaluate(tmp_path, '0'*64)
