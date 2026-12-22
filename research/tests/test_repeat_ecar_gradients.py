import numpy as np
import pytest

from scripts.repeat_ecar_gradients import contrast, fit, predict


def example():
    rng = np.random.default_rng(7)
    train, anchors = [], []
    for i in range(7):
        x = rng.normal(size=(8, 8))
        y = 12+i+x[:, 0]+.5*x[:, 1]+rng.normal(size=8)
        train.append((x, y))
        anchors.append((x[:2], y[:2], x[2:]))
    return fit(train, np.ones(7)), anchors


def test_contrast_fit_matches_hand_stacked_regularized_residuals():
    rng = np.random.default_rng(27)
    x = rng.normal(size=(12, 8))
    y = rng.normal(size=12)
    start = rng.normal(size=8)
    lhs = np.vstack((x, 4*np.eye(8)))
    rhs = np.r_[y, 4*start]
    expected = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    np.testing.assert_allclose(contrast(x, y, start), expected, atol=1e-12)


def test_plate_reordering_and_anchor_exchange():
    model, anchors = example()
    p = predict(model, anchors)
    replay = predict(model, [(x[::-1], y[::-1], q[::-1]) for x, y, q in anchors[::-1]])
    assert len(p) == 7
    for original, permuted in zip(p, replay[::-1], strict=True):
        assert original.keys() == permuted.keys()
        for key in original:
            np.testing.assert_allclose(original[key], permuted[key][::-1], atol=1e-10)


def test_offset_equivariance_identical_anchors_and_unrelated_plates():
    model, anchors = example()
    original = predict(model, anchors)
    changed = predict(model, [(x, y+11., q) for x, y, q in anchors])
    for a, b in zip(original, changed, strict=True):
        for key in a:
            np.testing.assert_allclose(a[key]+11., b[key], atol=1e-10)
    x = np.zeros((2, 8))
    equal = predict(model, [(x, np.array([4., 6.]), x)])[0]
    for v in equal.values():
        np.testing.assert_allclose(v, 5.)
    isolated = predict(model, anchors[:1])[0]
    np.testing.assert_allclose(isolated['source_gradient'], original[0]['source_gradient'])
    assert not np.allclose(isolated['pooled_gradient'], original[0]['pooled_gradient'])


def test_known_linear_response_recovers_exactly_without_target_or_identifiers():
    rng = np.random.default_rng(75)
    x = rng.normal(size=(12, 8))
    model = fit([(x, x[:, 0]+10)], np.ones(1))
    row = predict(model, [(x[:2], x[:2, 0]+10, x[2:])])[0]
    for v in row.values():
        np.testing.assert_allclose(v, x[2:, 0]+10, atol=1e-10)
    with pytest.raises(ValueError):
        predict(model, [(x[:2], x[:, 0], x[2:])])
    with pytest.raises(ValueError):
        fit([(x, x[:, 0])], np.zeros(1))
