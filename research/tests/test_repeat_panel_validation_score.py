import numpy as np
import pytest

from scripts import repeat_panel_validation_score as study
from scripts.repeat_surface_score import GRID, WIDTHS


def test_each_new_blend_and_individual():
    rng = np.random.default_rng(128)
    cdf = np.sort(rng.random((13, 11, 6, 64)), axis=-1).astype('f')
    y = rng.poisson(12, (11, 6))
    methods, by_marker = study.measure(cdf, y)
    assert methods[-1] == 'conditional' and by_marker.shape == (211, 6)
    assert '25:kumo+continued_refit' in methods
    for j, name in enumerate(methods):
        tag, _, pair = name.rpartition(':')
        first, _, other = pair.partition('+')
        estimate = cdf[study.INDIVIDUALS.index(first)].astype(float)
        if other:
            w = float(tag)/100 if tag else .5
            estimate = w * estimate + (1-w) * cdf[study.INDIVIDUALS.index(other)].astype(float)
        expected = (((estimate - (y[..., None] <= GRID[:-1]))**2) @ WIDTHS).mean(0)
        np.testing.assert_allclose(by_marker[j], expected, atol=1e-12, rtol=0.)


def test_full_field_and_fixed_controls():
    rng = np.random.default_rng(19)
    old = dict(donors=['S1', 'S2', 'S3'], scores=rng.random((3, 5)), methods=['a', 'b', 'c', 'd', 'e'])
    row = dict(donors=old['donors'], scores=rng.random((3, 211)))
    risk = dict(donors=old['donors'], scores=rng.random((3, 146)))
    channel = dict(donors=old['donors'], scores=rng.random((3, 211)))
    names = study.measure(np.ones((13, 2, 6, 64)), np.ones((2, 6)))[0]
    prior = [('prior', old['methods'], old), ('risk', [str(i) for i in range(146)], risk),
             ('channel', [str(i) for i in range(211)], channel)]
    result = study.assess(prior, names, row, draws=40)
    assert len(result) == 15
    assert result['field']['competitors'] == 572
    assert result['previous']['competitors'] == 362
    assert result['quarter']['winner'] == '25:kumo+continued_refit'
    row['donors'] = row['donors'][::-1]
    with pytest.raises(ValueError):
        study.assess(prior, names, row, draws=40)


def test_detect_changed_reference_input_and_query_labels(tmp_path):
    for sub in ('paired', 'local'):
        (tmp_path/sub).mkdir()
    token = 'study-1'
    p = tmp_path/'paired'/(token+'.npz')
    sample = dict(x=np.ones((128, 7), int), y=np.ones((128, 6), int), reference_ids=np.arange(128))
    np.savez(p, **sample)
    sha = study.digest(p)
    local = np.zeros((128, 6, 64), 'f')
    np.savez(tmp_path/'local'/p.name, ids=sample['reference_ids'], cdf=local, source=sha)
    np.testing.assert_array_equal(study.local_folds(tmp_path, token, sample, sha), local)
    sample['y'][0, 0] = 2
    with pytest.raises(ValueError):
        study.local_folds(tmp_path, token, sample, sha)
    np.savez(p, **sample, query_y=np.ones((768, 6)))
    with pytest.raises(ValueError):
        study.local_folds(tmp_path, token, sample, study.digest(p))
