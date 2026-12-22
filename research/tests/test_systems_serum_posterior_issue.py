"""Cross-fitting tests for 755 on artificial sequencing measurements."""
import json

import numpy as np
import pytest

from scripts import systems_serum_posterior as driver
from scripts import systems_serum_split as split
from vhcell.systems_serum_posterior import EXPERTS, mixed_median


def fixture():
    rng = np.random.default_rng(7551)
    chrom = np.repeat([f'chr{i}' for i in range(8)], 30)
    raw = rng.poisson(3., (len(chrom), 2, 2, 2)).astype(float)
    raw[::5] = 0.
    blocks = {k:rng.normal(size=(len(chrom), 4)) for k in
              ('source','architecture','estradiol','degree','embedding')}
    blocks['source'][:, 0] = np.arange(len(chrom)) % 2
    return raw, split.split_axis(chrom), blocks


def test_query_visibility_and_saved_outputs(tmp_path):
    raw, groups, blocks = fixture()
    val = driver.predict_split(raw, groups, (0,), .1, blocks, 'posterior')
    altered = raw.copy()
    altered[groups == 0, 1] = 5e5
    altered[groups == 0, 0, :, 1] = 55.
    check = driver.predict_split(altered, groups, (0,), .1, blocks, 'posterior')
    assert set(val['values']) == set(EXPERTS)
    for k in EXPERTS:
        np.testing.assert_array_equal(val['values'][k][:, 0], check['values'][k][:, 0])
    for key in ('nuisance', 'probability', 'quantiles'):
        np.testing.assert_array_equal(val[key][:, 0], check[key][:, 0])
    observed = mixed_median(val['probability'].ravel(), val['quantiles'].reshape(-1, 5))
    np.testing.assert_array_equal(observed, val['values']['mixed_median'].ravel())


def test_complete_nested_calibration(tmp_path):
    raw, groups, blocks = fixture()
    dest = tmp_path/'primary'
    predictions = driver.run_mode(raw, groups, .1, blocks, 'posterior', dest, lambda:None)
    assert list(predictions) == ['posterior', *EXPERTS, 'posterior_convex', 'no_mixture']
    assert all(v.shape == (len(groups), 2) and np.isfinite(v).all() for v in predictions.values())
    assert len(list(dest.glob('*.npz'))) == 10
    fit = json.loads((dest/'coefficients.json').read_bytes())
    for i in range(4):
        with np.load(dest/f'{i}.npz') as saved:
            p = np.stack([saved[key] for key in EXPERTS], axis=2)
            ref = predictions['posterior_convex'][groups == i]
            np.testing.assert_allclose(p @ np.array(fit[str(i)]['weights']), ref, atol=1e-14)
            np.testing.assert_array_equal(saved['indices'], np.flatnonzero(groups == i))
            assert saved['nuisance'].shape == (*ref.shape, 4)
    with pytest.raises(FileExistsError):
        driver.run_mode(raw, groups, .1, blocks, 'posterior', dest, lambda:None)


def test_no_assay_branch_is_invariant_to_test_reference():
    raw, groups, blocks = fixture()
    held = (1, 3)
    selected = np.isin(groups, held)
    val = driver.predict_split(raw, groups, held, .1, blocks, 'no_reference')
    raw[selected] *= 77.
    replay = driver.predict_split(raw, groups, held, .1, blocks, 'no_reference')
    assert not replay['features'].any()
    assert replay['nuisance'].shape[-1] == 0
    for k in EXPERTS:
        np.testing.assert_array_equal(val['values'][k], replay['values'][k])
