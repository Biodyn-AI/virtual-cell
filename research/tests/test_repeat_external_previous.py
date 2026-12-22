"""Preserve registered linear mixtures, local alternatives and single-channel omissions."""
from hashlib import sha256
import json

import numpy as np
import pytest

from scripts import repeat_external_previous as study


def packet(n):
    return dict(x=np.ones((n, 7), int), y=np.zeros((n, 6), int), query=np.ones((768, 7), int),
                ids=np.arange(128, 896), reference_ids=np.arange(n))


def forecast(value):
    return np.broadcast_to(np.float32(value), (768, 6, 64))


@pytest.fixture
def spec(monkeypatch):
    weights = dict(names=['kumo', 'tabdpt'], mean=[.25, .75], minimax=[.5, .5])
    fit = dict(mixtures=dict.fromkeys(('213', '214', '215'), weights), adaptive={})
    encoded = json.dumps(fit, sort_keys=True, separators=(',', ':'))
    monkeypatch.setattr(study, 'SPEC_SHA', sha256(encoded.encode()).hexdigest())
    return fit


@pytest.mark.parametrize(('budget', 'n', 'size'), [('short', 16, 2), ('full', 128, 17)])
def test_comparison_order_and_both_reference_sizes(monkeypatch, spec, budget, n, size):
    model = dict(budget=budget, model=((('small', dict(enumerate(range(4)))), {}), {}))
    field = dict.fromkeys(study.controls.METHODS[budget], forecast(.5))
    field.update(kumo=forecast(.25), tabdpt=forecast(.75))

    def predict(x, y, query, bank, fit):
        assert len(x) == len(y) == 128 and len(query) == 768 and fit == {}
        assert list(bank) == list(study.adaptive.EXPERTS)
        return dict.fromkeys(study.adaptive.COLUMNS, forecast(.375))

    def omit(students, sample):
        assert students == list(range(4)) and sample['y'].shape == (128, 6)
        return forecast(.5), np.stack([forecast(i/8) for i in range(7)]), forecast(.625), None

    monkeypatch.setattr(study.adaptive, 'predict', predict)
    monkeypatch.setattr(study.omission, 'issue', omit)
    extra = study.predict(model, packet(n), field, spec)
    assert list(extra) == study.METHODS[budget] and len(extra) == size and not extra.keys() & field.keys()
    assert all(v.shape == (768, 6, 64) and v.dtype == np.float32 for v in extra.values())
    for tag in (('213', '214') if n == 128 else ('215',)):
        np.testing.assert_array_equal(extra['mean' + tag], forecast(.625))
        np.testing.assert_array_equal(extra['minimax' + tag], forecast(.5))
    if n == 128:
        np.testing.assert_array_equal(extra['updated'], forecast(.59375))
        np.testing.assert_array_equal(extra['selected'], forecast(.625))
        np.testing.assert_array_equal(extra['without_CD27'], forecast(.25))
        np.testing.assert_array_equal(extra['adaptive'], forecast(.375))


def test_reject_other_fit_unknown_controls_and_hidden_fields(spec):
    full = dict(budget='full')
    field = dict.fromkeys(study.controls.METHODS['full'], forecast(.5))
    sample = packet(128)
    for wrong in [dict(sample, hidden=np.zeros((768, 6))), dict(sample, ids=np.arange(768)), packet(16)]:
        with pytest.raises(ValueError):
            study.predict(full, wrong, field, spec)
    with pytest.raises(ValueError):
        study.predict(full, sample, dict(field, extra=forecast(.5)), spec)
    with pytest.raises(ValueError):
        study.predict(full, sample, field, dict(spec, adaptive={'changed': True}))
