from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_covariance_basis_and_partition_match_direct_svd():
    from competitive_feng_denoise30 import covariance_basis, filter_signature

    rng = np.random.default_rng(761)
    train = rng.normal(size=(15, 10)) * np.linspace(0.1, 1, 10)
    train[:, 3] = 2
    query = rng.normal(size=(3, 10))
    center, scale, basis = covariance_basis(train, 6)
    np.testing.assert_allclose(center, train.mean(axis=0))
    expected = np.linalg.svd((train - center) / scale, full_matrices=False)[2][:4]
    score = ((query - center) / scale) @ expected.T
    projected = (score @ expected) * scale
    np.testing.assert_allclose(
        filter_signature(query, center, scale, basis[:4], 1, 0), center + projected, atol=1e-12
    )
    np.testing.assert_allclose(
        filter_signature(query, center, scale, basis[:4], 0, 1), query - projected, atol=1e-12
    )


def test_validation_requires_both_endpoints_and_stable_fallback():
    from competitive_feng_denoise30 import select_rule

    baseline = {'mae': 1.0, 'association': 0.02}
    ledger = {
        'unfiltered_mean': baseline,
        'better_error': {'mae': 0.95, 'association': 0.01},
        'better_identity': {'mae': 1.1, 'association': 0.03},
        'identical': baseline,
    }
    assert select_rule(ledger) == 'unfiltered_mean'
    ledger['better_both'] = {'mae': 0.98, 'association': 0.03}
    assert select_rule(ledger) == 'better_both'


def test_source_roster_is_unique_disjoint_and_independent_of_input_order():
    from competitive_feng_denoise30 import reserve

    assert reserve(['a', 'a', 'b', 'c', 'd'], ['a', 'b', 'c'], {'b'}, 500) == ['c']
    assert reserve(['y', 'x', 'z'], ['x', 'y', 'z'], set(), 2) == reserve(
        ['x', 'z', 'y'], ['x', 'z', 'y'], set(), 2
    )


def test_portable_query_applies_covariance_filter_before_changing_units(tmp_path, monkeypatch):
    import competitive_feng_denoise30 as model
    from competitive_crispri import dump

    donor = np.array([[5.0, 7.0]])
    np.savez(
        tmp_path / 'fit.npz',
        genes=['a', 'b'],
        center=[1.0, 1.0],
        scale=[2.0, 3.0],
        basis=[[1.0, 0.0]],
        shared=0.5,
        residual=1.0,
        offset=[0.1, 0.2],
        receiving_mean=[2.0, 2.0],
        source_mean=[1.0, 1.0],
        slope=[2.0, 1.0],
        gain=1.0,
    )
    dump(
        tmp_path / 'lock.json',
        {'fit_sha256': model.file_hash(tmp_path / 'fit.npz'), 'selected': 'frozen_rule'},
    )
    monkeypatch.setattr(model, 'nour', lambda atlas, targets, genes: donor)
    got = model.named(tmp_path / 'fit.npz', tmp_path / 'lock.json', tmp_path, 'target', ['b', 'a'])
    assert list(got['values']) == ['b', 'a']
    np.testing.assert_allclose(list(got['values'].values()), [8.2, 6.1])
