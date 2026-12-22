import json

import numpy as np
import pytest

from scripts import repeat_external_controls as study


def packet(n):
    return dict(x=np.ones((n, 7), dtype='i'), y=np.zeros((n, 6), dtype='i'),
                query=np.ones((768, 7), dtype='i'), reference_ids=np.arange(n), ids=np.arange(128, 896))


def forecasts(names, value=.5):
    return dict.fromkeys(names, np.broadcast_to(np.float32(value), (768, 6, 64)))


@pytest.mark.parametrize(('budget', 'n', 'size', 'last'),
                         [('full', 128, 71, 'pooled'), ('short', 16, 80, 'adaptive16')])
def test_original_controls_in_order_and_reused_forest(budget, n, size, last, tmp_path, monkeypatch):
    controls = study.controls
    methods = study.METHODS[budget]
    fitted = []
    monkeypatch.setattr(controls.baselines, 'historical_profiles', lambda path: path)
    monkeypatch.setattr(controls.forest, 'fit', lambda path: fitted.append(path) or path)

    def traditional(history, x, y, query):
        assert history == tmp_path / 'development.npz' and len(x) == n
        return forecasts(controls.TRADITIONAL)

    def historical(trees, sample):
        assert trees == tmp_path / 'training' and len(sample['y']) == n
        return forecasts(controls.HISTORICAL, .25)

    monkeypatch.setattr(controls.baselines, 'predict', traditional)
    if budget == 'full':
        names = methods[41:]
        monkeypatch.setattr(controls.forest, 'predict', historical)
        monkeypatch.setattr(study.sparse, 'load_state', lambda folder, protocol: (protocol, dict(methods=names)))

        def personalized(state, sample, *, protocol):
            assert state[0] == protocol == 214
            return forecasts(names, .75)

        monkeypatch.setattr(study.sparse, 'personalized', personalized)
    else:
        (tmp_path / 'reduced.json').write_text(json.dumps({'test': True}))
        monkeypatch.setattr(controls, 'historical', historical)
        monkeypatch.setattr(controls.networks, 'load', lambda folder: (folder, {}))
        monkeypatch.setattr(controls, 'compact', lambda nets, sample: forecasts(controls.COMPACT))
        monkeypatch.setattr(study.short, 'load_state', lambda folder: folder)
        monkeypatch.setattr(study.short, 'personalized', lambda state, sample:
                            (forecasts(controls.LIMITED), forecasts(study.short.LEARNED)))

        def adapt(sample, field, fit):
            assert list(field) == study.short.METHODS and fit == {'test': True}
            return forecasts(study.reduced.METHODS[-4:], .75)

        monkeypatch.setattr(study.reduced, 'adapt', adapt)
    state = study.load(tmp_path, tmp_path / 'training', tmp_path / 'development.npz', budget)
    public = forecasts(reversed(controls.PUBLIC), .125)
    cyto = forecasts(['cytovi'], .375)['cytovi']
    for _ in range(2):
        field = study.predict(state, packet(n), public, cyto, budget)
        assert list(field) == methods and len(field) == size and methods[-1] == last
        assert list(field)[:39] == list(study.sparse.CONVENTIONAL)
        assert all(c.shape == (768, 6, 64) and c.dtype == np.float32 for c in field.values())
        assert [field[k][0, 0, 0] for k in ('kumo', 'cytovi', 'history_forest', last)] == [.125, .375, .25, .75]
    assert fitted == [tmp_path / 'training']
    for wrong in [dict(packet(n), target=np.zeros((768, 6))), packet(144 - n),
                  dict(packet(n), reference_ids=np.arange(128, 128+n))]:
        with pytest.raises(ValueError):
            study.predict(state, wrong, public, cyto, budget)
    with pytest.raises(ValueError):
        study.predict(state, packet(n), public, cyto[:, :-1], budget)
    with pytest.raises(ValueError):
        study.predict(state, packet(n), {**public, 'other': cyto}, cyto, budget)
    with pytest.raises(ValueError):
        study.predict(state, packet(n), public, cyto, 'invalid')


def test_reject_changed_budget_and_method_order_before_fitting(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        study.load(tmp_path, tmp_path, tmp_path, 'other')
    monkeypatch.setattr(study.sparse, 'load_state',
                        lambda folder, protocol: (None, dict(methods=list(reversed(study.METHODS['full'][41:])))))
    with pytest.raises(ValueError):
        study.load(tmp_path, tmp_path, tmp_path, 'full')
