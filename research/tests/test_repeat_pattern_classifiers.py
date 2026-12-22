"""Exercise the public classifier interfaces with synthetic tensors and estimator stubs."""
from contextlib import nullcontext
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import repeat_pattern_classifiers as direct


def sample(width=7):
    rng = np.random.default_rng(42)
    return (rng.integers(10, size=(128, width)), np.resize([61, 2, 17], 128),
            rng.integers(10, size=(768, width)))


@pytest.fixture
def torch(monkeypatch):
    calls = []
    stub = SimpleNamespace(manual_seed=calls.append, set_num_threads=lambda n: None,
                           inference_mode=nullcontext)
    monkeypatch.setitem(sys.modules, 'torch', stub)
    return calls


def check_prediction(pred):
    assert pred.shape == (768, 64) and pred.dtype == np.float64
    expected = np.zeros_like(pred)
    expected[:, [2, 17, 61]] = [.2, .5, .3]
    np.testing.assert_allclose(pred, expected)
    np.testing.assert_allclose(pred.sum(1), 1., atol=1e-14, rtol=0.)


@pytest.mark.parametrize('engine,width', [('tabicl', 7), ('tabdpt', 6)])
def test_offline_tabular_estimators(monkeypatch, tmp_path, torch, engine, width):
    x, codes, query = sample(width)
    path = tmp_path / 'stub'
    path.touch()

    class Model:
        def __init__(self, **options):
            assert options['device'] == 'cpu'
            if engine == 'tabicl':
                assert options['model_path'] == path and not options['allow_auto_download']
                assert options['n_estimators'] == 8 and options['random_state'] == 42
                assert options['support_many_classes'] and not options['kv_cache']
            else:
                assert options['model_weight_path'] == str(path)
                assert not options['use_flash'] and not options['compile']

        def fit(self, train, labels):
            np.testing.assert_allclose(train, np.log1p(x))
            np.testing.assert_array_equal(labels, np.resize([2, 0, 1], 128))
            self.classes_ = np.arange(3)

        def predict_proba(self, held):
            np.testing.assert_allclose(held, np.log1p(query))
            return np.tile(np.array([.2, .5, .3], dtype='f4'), (len(held), 1))

        def ensemble_predict_proba(self, held, **options):
            assert options['n_ensembles'] == 8 and options['context_size'] == 128 and options['seed'] == 42
            return self.predict_proba(held)

    monkeypatch.setitem(sys.modules, engine, SimpleNamespace(TabICLClassifier=Model, TabDPTClassifier=Model))
    check_prediction(direct.predict(engine, x, codes, query, path))
    assert 42 in torch


@pytest.mark.parametrize('wrong', [None, 'cache', 'columns', 'online'])
def test_kumo_named_columns_offline_cache_and_cleanup(monkeypatch, tmp_path, torch, wrong):
    import pandas as pd

    x, codes, query = sample()
    cleared = []
    monkeypatch.setenv('HF_HUB_CACHE', str(tmp_path))
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    cache = tmp_path / 'other' if wrong == 'cache' else tmp_path
    constants = SimpleNamespace(HF_HUB_CACHE=str(cache), HF_HUB_OFFLINE=wrong != 'online')
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(constants=constants))

    class Model:
        def __init__(self, task, size, device):
            assert (task, size, device) == ('classification', 'large', 'cpu')
            assert os.environ['HF_HUB_OFFLINE'] == '1'

        def fit(self, x, y, num_estimators):
            assert num_estimators == 8
            np.testing.assert_allclose(x.to_numpy(), np.log1p(sample()[0]))
            names = sorted(y['target'].unique())
            np.testing.assert_array_equal(y['target'], np.asarray(names)[np.resize([2, 0, 1], 128)])
            self.names = names

        def predict(self, held):
            np.testing.assert_allclose(held.to_numpy(), np.log1p(query[held.index]))
            names = self.names[::-1]
            if wrong == 'columns':
                names[0] = 'unexpected'
            frame = pd.DataFrame(np.tile([.3, .5, .2], (len(held), 1)), columns=names)
            return SimpleNamespace(to_pandas=lambda: frame)

        def clear(self):
            cleared.append(True)

    def table(df, stypes, device):
        assert device == 'cpu'
        assert set(stypes.values()) == ({'categorical'} if 'target' in df else {'numerical'})
        return df

    monkeypatch.setitem(sys.modules, 'sdm', SimpleNamespace(
        TableTensor=SimpleNamespace(from_pandas=table), models=SimpleNamespace(KumoTabular=Model)))
    if wrong is None:
        check_prediction(direct.predict('kumo', x, codes, query, tmp_path))
    else:
        with pytest.raises(ValueError):
            direct.predict('kumo', x, codes, query, tmp_path)
    assert cleared == ([] if wrong in ('cache', 'online') else [True])


@pytest.mark.parametrize('engine', ['tabicl', 'tabdpt', 'kumo'])
def test_constant_reference_is_a_point_mass_without_loading(engine, tmp_path):
    x, codes, query = sample()
    codes.fill(63)
    expected = np.zeros((768, 64))
    expected[:, 63] = 1.
    np.testing.assert_array_equal(direct.predict(engine, x, codes, query, tmp_path), expected)


@pytest.mark.parametrize('bad', ['features', 'code', 'query', 'float', 'engine'])
def test_invalid_inputs_rejected_before_public_imports(bad, tmp_path):
    x, codes, query = sample()
    if bad == 'features':
        x = x[:, :-1]
    if bad == 'code':
        codes[0] = 64
    if bad == 'query':
        query[0, 0] = -1
    if bad == 'float':
        x = x.astype(float)
    with pytest.raises(ValueError):
        direct.predict('other' if bad == 'engine' else 'kumo', x, codes, query, tmp_path)


@pytest.mark.parametrize('bad', [[0., np.nan, 1.], [1., -.1, .1], [.2, .5, .2], [.4, .6]])
def test_bad_public_output_is_not_silently_normalized(monkeypatch, tmp_path, torch, bad):
    path = tmp_path / 'stub'
    path.touch()
    model = SimpleNamespace(fit=lambda x, y: None, ensemble_predict_proba=lambda q, **k: np.tile(bad, (768, 1)))
    monkeypatch.setitem(sys.modules, 'tabdpt', SimpleNamespace(TabDPTClassifier=lambda **k: model))
    with pytest.raises(ValueError):
        direct.predict('tabdpt', *sample(), path)
