from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from competitive_expanded_inputs import register


def test_new_interventions_exclude_the_historical_roster_and_split_without_overlap():
    names = [f'gene{i}' for i in range(1400)]
    out = register(names[::-1], names, names, names[:300])
    assert len(set(out['targets'])) == 1000
    assert not set(out['targets']).intersection(names[:300])
    assert list(map(len, out['splits'].values())) == [600, 200, 200]
    assert register(names, names, names, names[:300]) == out


def test_gene_mapping_transports_effects_and_preserves_recipient_mean():
    from competitive_expanded import transfer

    source = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 3.0]])
    observed = source * [2.0, 4.0] + [1.0, -2.0]
    fitted = transfer(source, observed, source, 0.0)
    np.testing.assert_allclose(fitted, observed, atol=1e-9)
    np.testing.assert_allclose(
        transfer(source, observed, source.mean(axis=0, keepdims=True), 7.0),
        observed.mean(axis=0, keepdims=True),
        atol=1e-9,
    )


def test_portable_slope_model_matches_batch_transfer_without_receiving_measurements():
    from competitive_expanded import transfer
    from competitive_expanded import coefficients
    from predict_expanded_stem import apply

    x = np.array([[0.2, 1.0, 0.0], [0.5, -1.0, 0.0], [-0.4, 0.5, 0.0]])
    y = np.array([[0.04, 0.3, 0.4], [0.0, -0.2, 0.2], [-0.03, 0.2, 0.3]])
    query = np.array([[0.2, -2.0, 0.0]])
    slope = coefficients(x, y, 10.0)
    params = dict(source_mean=x.mean(axis=0), receiving_mean=y.mean(axis=0), slope=slope, gain=0.75)
    expected = y.mean(axis=0) + 0.75 * (transfer(x, y, query, 10.0) - y.mean(axis=0))
    np.testing.assert_allclose(apply(params, query), expected.astype(np.float32))


def test_specificity_null_cancels_shared_signal_and_detects_perturbation_pairs():
    from competitive_specificity import paired_excess

    rng = np.random.default_rng(928)
    common = rng.normal(size=30)
    profiles = common + 0.2 * rng.normal(size=(12, 30))
    np.testing.assert_allclose(
        paired_excess(profiles, np.broadcast_to(common, profiles.shape)), 0, atol=1e-14
    )
    assert paired_excess(profiles, profiles).min() > 0
