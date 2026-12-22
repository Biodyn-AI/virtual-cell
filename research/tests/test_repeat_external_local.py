"""Portable 128-cell reference folds and historical forecasts, using synthetic packets only."""
from hashlib import sha256
import json

import numpy as np
import pytest

from scripts import repeat_external_local as study
from scripts import repeat_panel_crossfit as crossfit


def packet():
    return dict(x=np.ones((128, 7), int), y=np.zeros((128, 6), int), query=np.ones((768, 7), int),
                ids=np.arange(128, 896), reference_ids=np.arange(128))


def test_exact_paired_subset_and_four_held_blocks(tmp_path):
    sample = packet()
    sample['x'][:, 0] = sample['reference_ids'] + 1
    paired, prediction = tmp_path / 'input.npz', tmp_path / 'output.npz'
    source = study.prepare(sample, paired)
    assert source == study.digest(paired)
    with np.load(paired) as ref:
        assert set(ref.files) == {'x', 'y', 'reference_ids'}
        for key in ref.files:
            np.testing.assert_array_equal(ref[key], sample[key], strict=True)

    def estimate(x, y, query):
        assert len(x) == len(y) == 96 and len(query) == 32
        assert not set(x[:, 0]) & set(query[:, 0])
        return np.broadcast_to(query[:, :1, None] / 128, (32, 6, 64))

    cdf = crossfit.predict(sample['x'], sample['y'], estimate)
    np.savez(prediction, source=source, ids=sample['reference_ids'], cdf=cdf)
    recovered = study.read_local(sample, paired, prediction)
    np.testing.assert_array_equal(recovered, cdf, strict=True)
    np.testing.assert_array_equal(recovered[:, 0, 0], np.arange(1, 129) / 128)
    for wrong in [dict(sample, y=sample['y']+1), dict(sample, reference_ids=sample['reference_ids'][::-1])]:
        with pytest.raises(ValueError):
            study.read_local(wrong, paired, prediction)
    for change in [dict(source='old'), dict(ids=sample['reference_ids'][::-1]), dict(cdf=cdf[:32]),
                   dict(cdf=-cdf), dict(cdf=cdf.astype(float)), dict(cdf=np.full_like(cdf, np.nan))]:
        np.savez(prediction, **{**dict(source=source, ids=sample['reference_ids'], cdf=cdf), **change})
        with pytest.raises(ValueError):
            study.read_local(sample, paired, prediction)


def test_wrong_budget_or_disallowed_fields_never_staged(tmp_path):
    sample = packet()
    for wrong in [dict(sample, x=sample['x'][:16]), dict(sample, ids=sample['ids'][::-1] - 1),
                  dict(sample, query_y=np.ones((768, 6))), dict(sample, query=sample['query'][:-1]),
                  dict(sample, y=-sample['y']-1)]:
        with pytest.raises(ValueError):
            study.prepare(wrong, tmp_path / 'bad.npz')
        assert not (tmp_path / 'bad.npz').exists()


def test_checked_specification_reuses_students_and_rejects_altered_fit(monkeypatch, tmp_path):
    students = dict.fromkeys(range(4))
    state = dict(budget='full', model=((('small', students), {}), {'hashes': {'student': 'a'}}))
    spec = dict(hashes={'net': 'b'}, prior_weights={'student': 'a'}, terms=['z', 'a'],
                deploy={'local': {'z': .1, 'a': .2}}, risk={})
    encoded = json.dumps(spec, sort_keys=True, separators=(',', ':'))
    monkeypatch.setattr(study, 'SPEC_SHA', sha256(encoded.encode()).hexdigest())
    monkeypatch.setattr(study.channel, 'load', lambda folder: ({}, {'net': 'b'}))
    loaded = study.load(state, tmp_path, json.loads(encoded))
    assert loaded['students'] == list(students.values())
    assert list(loaded['deploy']['local']) == ['z', 'a']
    with pytest.raises(ValueError):
        study.load(dict(state, budget='short'), tmp_path, spec)
    with pytest.raises(ValueError):
        study.load(state, tmp_path, dict(spec, deploy={}))
    monkeypatch.setattr(study.channel, 'load', lambda folder: ({}, {'net': 'changed'}))
    with pytest.raises(ValueError):
        study.load(state, tmp_path, spec)


def test_every_extra_distribution_and_held_forecast_source(monkeypatch):
    from types import SimpleNamespace
    sample = packet()
    forecast = np.full((768, 6, 64), .5, np.float32)
    full = dict.fromkeys(study.controls.METHODS['full'], forecast)
    original = list(full)
    local = np.full((128, 6, 64), .25, np.float32)
    students = [1, 2, 3, 4]
    models = {k: SimpleNamespace(base=k) for k in range(5, 9)}
    state = dict(students=students, models=models, deploy=dict.fromkeys(study.probability.ARMS),
                 risk={}, terms=['term'])
    monkeypatch.setattr(study.channel, 'predict',
                        lambda m, s, e: dict.fromkeys(study.channel.INDIVIDUALS, forecast))
    monkeypatch.setattr(study.risk, 'predict',
                        lambda s, e, nets, fit: dict.fromkeys(study.risk.ARMS, forecast))
    seen = []

    def folds(nets, x, y):
        seen.append(nets)
        return local * (2 if nets == students else 3)

    def design(x, y, query, field, ref):
        assert tuple(field) == study.probability.SOURCES
        np.testing.assert_array_equal(ref, np.stack((local * 3, local)))
        return field['channel'], {'term': None}

    monkeypatch.setattr(study.validation, 'student_folds', folds)
    monkeypatch.setattr(study.probability, 'design', design)
    monkeypatch.setattr(study.probability, 'apply', lambda base, terms, weights: base)
    new = study.predict(state, sample, full, local)
    assert seen == [students, list(models)] and list(full) == original
    assert list(new) == list(study.METHODS) and len(new) == 22 and not new.keys() & full.keys()
    assert all(v.shape == forecast.shape and v.dtype == np.float32 for v in new.values())
    with pytest.raises(ValueError):
        study.predict(state, sample, full, local[:-1])
    with pytest.raises(ValueError):
        study.predict(state, sample, dict(full, extra=forecast), local)
