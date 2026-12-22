import numpy as np
import pytest

from scripts import repeat_panel_crossfit as crossfit


def test_each_prediction_excludes_the_whole_block():
    x = np.arange(128 * 7).reshape(128, 7)
    y = np.arange(128 * 6).reshape(128, 6)
    calls = []

    def predicted(train, target, query):
        j = len(calls)
        held = np.arange(j * 32, (j+1) * 32)
        np.testing.assert_array_equal(query, x[held])
        np.testing.assert_array_equal(train, np.delete(x, held, axis=0))
        np.testing.assert_array_equal(target, np.delete(y, held, axis=0))
        calls.append(j)
        return np.full((32, 6, 64), j / 4)

    cdf = crossfit.predict(x, y, predicted)
    assert cdf.shape == (128, 6, 64)
    np.testing.assert_array_equal(cdf[:, 2, 1], np.repeat(np.arange(4) / 4, 32))


def test_changed_labels_do_not_alter_own_block():
    rng = np.random.default_rng(128)
    x = rng.poisson(1, (128, 7))
    y = rng.poisson(2, (128, 6))

    def predict(train, target, query):
        return np.full((len(query), 6, 64), 1 / (1 + target.mean()))

    original = crossfit.predict(x, y, predict)
    y[0, 0] += 1000
    revised = crossfit.predict(x, y, predict)
    np.testing.assert_array_equal(original[:32], revised[:32])
    assert (original[32:] != revised[32:]).all()


def test_refuse_query_input_and_bad_cdf():
    with pytest.raises(ValueError):
        crossfit.predict(np.ones((896, 7), int), np.ones((128, 6), int), None)
    with pytest.raises(ValueError):
        crossfit.predict(np.ones((128, 7), int), np.ones((128, 6), int), lambda *args: np.zeros(2))


def test_estimator_cleared_on_bad_quantiles():
    class Model:
        def fit(self, x, y, num_estimators):
            self.n = num_estimators

        def predict(self, queries):
            return type('Output', (), {'numerical_columns': ('wrong',)})

        def clear(self):
            self.cleared = True

    model = Model()
    with pytest.raises(ValueError):
        crossfit.run_fold(model, None, None, list(range(32)))
    assert model.cleared and model.n == 2
