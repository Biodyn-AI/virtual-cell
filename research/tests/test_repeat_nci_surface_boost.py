import numpy as np
import pytest

from scripts import repeat_nci_surface_boost as surface


POSITIONS = [0, 1, 2, 3, 5, 6, 7, 8]
PACKAGES = {'light': 'lightgbm', 'xgb': 'xgboost', 'cat': 'catboost', 'ridge': 'sklearn'}


def example():
    rng = np.random.default_rng(42)
    x, q = (rng.uniform(-1, 1, (n, 4)) for n in (72, 7))
    base = rng.normal(size=(len(x), 3, 3))
    held = rng.normal(size=(len(q), 3, 3))
    offsets = 10 * np.arange(9).reshape(3, 3)
    return x, base + offsets + x[:, :1, None], q, base, held


@pytest.mark.parametrize('engine', PACKAGES)
def test_order_and_centre_poisoning(engine):
    pytest.importorskip(PACKAGES[engine])
    x, y, q, base, held = example()
    predictions = surface.predict(x, y, q, base, held, engine, small=True)
    assert predictions.shape == (7, 8) and predictions.dtype == np.float64
    expected = held.reshape(len(q), 9)[:, POSITIONS] + 10*np.array(POSITIONS)
    np.testing.assert_allclose(predictions, expected, rtol=0., atol=1.1)
    y[:, 1, 1], base[:, 1, 1], held[:, 1, 1] = np.nan, np.inf, -np.inf
    poisoned = surface.predict(x, y, q, base, held, engine, small=True)
    np.testing.assert_array_equal(poisoned, predictions)


def test_ridge_matches_closed_form_per_position_and_independent_residuals():
    x, y, q, base, held = example()
    y[:, 0, 2] += x[:, 2] * 5
    y[:, 2, 0] = base[:, 2, 0] + 6
    z = (x - x.mean(0)) / x.std(0)
    residual = (y - base).reshape(len(x), 9)[:, POSITIONS]
    slopes = np.linalg.solve(z.T @ z + 50*np.eye(x.shape[1]), z.T @ (residual - residual.mean(0)))
    expected = held.reshape(len(q), 9)[:, POSITIONS] + residual.mean(0) + ((q-x.mean(0))/x.std(0)) @ slopes
    np.testing.assert_allclose(surface.predict(x, y, q, base, held, 'ridge'), expected, atol=1e-12, rtol=0.)


@pytest.mark.parametrize('engine,rounds,rate', [('light', 380, .067), ('xgb', 320, .075), ('cat', 450, .08)])
def test_original_plate_settings_and_small_mode(engine, rounds, rate):
    pytest.importorskip(PACKAGES[engine])
    model = surface.estimator(engine, small=False).get_params()
    column = 'iterations' if engine == 'cat' else 'n_estimators'
    assert model[column] == rounds and model['learning_rate'] == rate
    assert model['thread_count' if engine == 'cat' else 'n_jobs'] == 1
    assert model['random_seed' if engine == 'cat' else 'random_state'] == 42
    assert surface.estimator(engine, small=True).get_params()[column] == 4
    if engine == 'cat':
        assert model['allow_writing_files'] is False


@pytest.mark.parametrize('bad', ['x', 'width', 'y', 'base', 'held', 'response', 'query', 'engine'])
def test_invalid_input_rejected(bad):
    x, y, q, base, held = example()
    if bad == 'x':
        x = x[:, 0]
    elif bad == 'width':
        q = q[:, :-1]
    elif bad == 'y':
        y = y[:-1]
    elif bad == 'base':
        base = base[:, :, :1]
    elif bad == 'held':
        held = held.reshape(len(q), 9)
    elif bad == 'response':
        y[1, 1, 2] = np.nan
    elif bad == 'query':
        q[3, 0] = np.inf
    with pytest.raises(ValueError):
        surface.predict(x, y, q, base, held, 'unknown' if bad == 'engine' else 'ridge')
