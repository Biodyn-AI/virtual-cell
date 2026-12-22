import numpy as np
import pytest

from scripts import protein1128_predict as predict


def test_output_selects_frozen_ensemble(monkeypatch):
    def fake(models, refs, queries):
        assert refs.shape == (1, 128, 11)
        assert np.shape(queries) == (1, 768, 5)
        yield {'attention': np.ones((768, 6)), 'fallback': np.full((768, 6), .5)}
    monkeypatch.setattr(predict.transfer, 'forecast', fake)
    output = predict.predict(None, np.ones((128, 11)), np.ones((768, 5)))
    np.testing.assert_array_equal(output, np.full((768, 6), .5))


@pytest.mark.parametrize('bad', [np.ones((768, 11)), np.full((768, 5), -1.),
                                  np.full((768, 5), np.inf), np.full((768, 5), .1)])
def test_reject_outcomes_or_noncounts(bad):
    with pytest.raises(ValueError):
        predict.predict(None, np.ones((128, 11)), bad)


def test_refuse_mixed_assay_dimensions():
    with pytest.raises(ValueError):
        predict.predict(None, np.ones((2, 128, 11)), np.ones((1, 768, 5)))
