from hashlib import sha256
import json

import numpy as np
import pytest

from scripts import repeat_external_students as study


def forecasts(names, value=.25):
    return dict.fromkeys(names, np.broadcast_to(np.float32(value), (768, 6, 64)))


def test_supplements_use_one_person_and_all_study_split_fit(monkeypatch):
    sample = dict(x=np.ones((16, 7), int), y=np.zeros((16, 6), int), query=np.ones((768, 7), int),
                  ids=np.arange(768), reference_ids=np.arange(768, 784))
    field = forecasts(study.ORIGINAL)
    field.update(forecasts(['reliability'], .8))
    state = dict(joint='joint', capture='capture', neighbor='neighbor', mentor='mentor', split={'fits': 'all'})
    monkeypatch.setattr(study.joint, 'forecasts', lambda model, packet: forecasts(study.joint.METHODS, .3))
    monkeypatch.setattr(study.capture, 'predict', lambda model, packet: forecasts(study.capture.INDIVIDUALS, .4))
    monkeypatch.setattr(study.neighbor, 'predict', lambda model, packet: forecasts(study.neighbor.INDIVIDUALS, .5))
    monkeypatch.setattr(study.mentor, 'predict', lambda model, packet:
                        {**forecasts(study.mentor.INDIVIDUALS, .2), **forecasts(['soft'], .6)})

    def split(packet, experts, spec):
        assert packet is sample and spec == {'fits': 'all'} and tuple(experts) == study.EXPERTS
        assert experts['stable_anchored'] is field['stable_anchored']
        assert experts['stable_joint'][0, 0, 0] == pytest.approx(.3)
        return forecasts(study.ARMS, .7)

    monkeypatch.setattr(study.split, 'predict', split)
    predictions = study.predict(state, sample, field)
    assert list(predictions) == study.METHODS and len(predictions) == 31
    assert set(predictions).isdisjoint(study.ORIGINAL)
    assert all(c.shape == (768, 6, 64) and c.dtype == np.float32 for c in predictions.values())
    for key, value in [('joint', .3), ('capture_stress', .4), ('neighbor_local', .5), ('split', .7), ('mentor', .51)]:
        assert predictions[key][0, 0, 0] == pytest.approx(value)
    for invalid in [dict(sample, target=np.zeros((768, 6))), dict(sample, x=np.ones((128, 7), int)),
                    dict(sample, query=np.zeros((768, 7), int)), dict(sample, reference_ids=np.arange(16))]:
        with pytest.raises(ValueError):
            study.predict(state, invalid, field)
    with pytest.raises(ValueError):
        study.predict(state, sample, {**field, 'reliability': np.zeros((768, 7, 64))})
    del field['marginal']
    with pytest.raises(ValueError):
        study.predict(state, sample, field)


def test_verify_releases_fallback_and_staged_checkpoints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / 'results'
    folder.mkdir()
    hashes = {}
    for mode in ('stable', 'spectrum'):
        for label in ('limited', 'joint', 'capture', 'neighbor', 'mentor'):
            path = tmp_path / f'{mode}_{label}.pt'
            path.write_bytes(path.name.encode())
            hashes[path.name] = study.digest(path)
            path.with_suffix('.sha256').write_text(hashes[path.name] + '  ' + path.name)

    def subset(label):
        return {k: v for k, v in hashes.items() if k.endswith('_' + label + '.pt')}

    fit = dict(methods=list(study.EXPERTS), fits=dict.fromkeys(study.ARMS, 'all'), omitted={'Berlin': 'wrong'})
    fit_path = folder / 'repeat_split_fit.json'
    fit_path.write_text(json.dumps(fit))
    monkeypatch.setattr(study.joint, 'load', lambda path, folder: ('joint', {**subset('limited'), **subset('joint')}))
    for label, module in [('capture', study.capture), ('neighbor', study.neighbor), ('mentor', study.mentor)]:
        monkeypatch.setattr(module, 'load', lambda path, key=label: (key, subset(key)))

    released = False

    def report(name, label):
        if label == 'split':
            return dict(spec=study.digest(fit_path)), 'checked'
        if label == 'mentor':
            if not released:
                raise FileNotFoundError('Unreleased')
            return dict(hashes={**subset('mentor'), **subset('capture'), **subset('neighbor')}), 'checked'
        return dict(hashes=subset(label) if label != 'joint' else {**subset('limited'), **subset(label)}), 'checked'

    monkeypatch.setattr(study.joint, 'report_file', report)
    with pytest.raises(FileNotFoundError):
        study.specification()
    spec = study.specification(mentor_folder=tmp_path)
    assert spec['hashes'] == hashes and spec['split'] == {k: fit[k] for k in ('methods', 'fits')}
    released = True
    assert study.specification() == spec
    encoded = json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()
    monkeypatch.setattr(study, 'SPEC_SHA', sha256(encoded).hexdigest())
    state = study.load(tmp_path, spec)
    assert state['mentor'] == 'mentor' and state['capture'] == 'capture'
    hashes['stable_neighbor.pt'] = 'mismatch'
    with pytest.raises(ValueError):
        study.load(tmp_path, spec)
    hashes['stable_neighbor.pt'] = spec['hashes']['stable_neighbor.pt']
    spec['split']['fits']['shared'] = 'wrong'
    with pytest.raises(ValueError):
        study.load(tmp_path, spec)
    (tmp_path / 'stable_mentor.pt').write_bytes(b'changed')
    with pytest.raises(ValueError):
        study.specification(mentor_folder=tmp_path)
