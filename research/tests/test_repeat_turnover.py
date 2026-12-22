import numpy as np
from scripts.repeat_turnover import issue, correct, site_prior


def test_single_exponential_and_dilution_transfer():
    early = np.array([[0.72, 0.72, 0.72], [0.6, 0.6, 0.6], [0.81, 0.81, 0.81]])
    ref = dict(gene=np.array(list("ABC")), early=early, late=early**4)
    q = np.sqrt(early[:, 0]) * np.exp(-0.02 * 6)
    receiving = dict(
        gene=ref["gene"],
        early=np.tile(q[:, None], (1, 4)),
        ids=ref["gene"],
        anchor=np.array([True, False, False]),
    )
    exponent, dilution, global_e, matched = site_prior(ref, receiving)
    np.testing.assert_allclose(exponent, 4)
    assert np.isclose(dilution, 0.02) and matched.all()
    for predicted in issue(ref, receiving)[0].values():
        assert np.isfinite(predicted).all()
    np.testing.assert_allclose(
        issue(ref, receiving)[0]["historical_curvature_dilution"], q**4
    )


def test_calibration_only_reads_allowed_anchors():
    q = np.linspace(0.1, 0.9, 8)
    base = q**2
    late = base + 0.1
    mask = np.array([True] * 5 + [False] * 3)
    pred = correct(q, base, late, mask)
    late[~mask] = 100
    np.testing.assert_allclose(correct(q, base, late, mask), pred)
    np.testing.assert_allclose(pred, base + 0.1)
