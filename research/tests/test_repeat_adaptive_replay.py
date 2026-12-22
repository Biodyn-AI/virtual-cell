import csv
from hashlib import sha256

import numpy as np
import pytest

from scripts import repeat_adaptive_replay as audit
from scripts import repeat_adaptive_score as score
from scripts.repeat_sparse_replay import field


def test_paired_reselection_and_all_fixed_bounds():
    names = ['a', 'b', 'adaptive']
    losses = np.array([[.9, .1, .2], [.4, .8, .3], [.2, .5, .2], [.1, .5, .5]])
    saved = score.compare(losses, names, 128, True)
    stats = audit.verify(losses, names, saved, 128, detailed=True)
    assert stats['verified_fixed_rivals'] == 2
    assert stats['interval97_5'] == pytest.approx(saved['interval97_5'])
    with pytest.raises(ValueError):
        audit.verify(losses, names, dict(saved, seed=214), 128, detailed=True)
    saved['every_fixed_rival']['b']['interval99_375'][0] += .2
    with pytest.raises(AssertionError):
        audit.verify(losses, names, saved, 128, detailed=True)
    del saved['every_fixed_rival']['b']
    with pytest.raises(ValueError):
        audit.verify(losses, names, saved, 128, detailed=True)


def test_perfect_and_partially_perfect_rival():
    names = ['fixed', 'adaptive']
    for rival in ([0., 0.], [0., .3]):
        losses = np.column_stack((rival, [.4, .6]))
        saved = score.compare(losses, names, 128)
        stats = audit.verify(losses, names, saved, 128)
        assert stats['percent_uncertainty'] is None
        assert stats['percent'] == saved['percent']


def test_reconstruct_both_aggregate_only_rivals():
    spec = dict(names=['b', 'a'], deploy={'mean': [.5, .5], 'minimax': [.2, .8]})
    row = dict(methods=['a', 'b', 'a+b', 'pooled'], scores=[[1., 4., 2.25, 2.]])
    np.testing.assert_allclose(audit.mixtures(row, spec), [[2.25, 1.44]])


def test_independent_forecast_integrals_and_shuffles(tmp_path):
    for folder in ('calibration', 'standalone', 'forecasts', 'outcomes'):
        (tmp_path/folder).mkdir()
    rng = np.random.default_rng(42)
    ids = np.array([str(i) for i in range(896)])
    key = 'synthetic'
    name = key+'.npz'
    path = tmp_path/'calibration'/name
    target = tmp_path/'outcomes'/name
    np.savez(path, ids=ids[128:], reference_ids=ids[:128], x=np.ones((128, 7), 'i4'),
             y=np.zeros((128, 6), 'i4'), query=np.ones((768, 7), 'i4'))
    y = rng.integers(30, size=(768, 6))
    y[0, 0] = 9000
    cdf = np.sort(rng.random((5, 768, 6, 64), dtype=np.float32), axis=-1)
    source = score.digest(path)
    np.savez(tmp_path/'forecasts'/name, ids=ids[128:], names=score.NAMES, source=source, cdf=cdf[1:])
    np.savez(tmp_path/'standalone'/name, ids=ids[128:], source=source, cdf=cdf[0])
    np.savez(target, ids=ids[128:], y=y)
    original = ((cdf[0].astype(float)-(y[..., None] <= score.GRID[:-1]))**2 @ score.WIDTHS).mean(0)

    def run(person):
        return person(tmp_path, tmp_path, key, sha256(cdf[0]).hexdigest(), original,
                      np.random.default_rng(20261214217))

    expected = run(score.person)
    actual = run(audit.person)
    for array, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(array, reference, rtol=0, atol=1e-12)
    np.savez(target, ids=ids[128:][::-1], y=y)
    with pytest.raises(ValueError):
        run(audit.person)
    np.savez(target, ids=ids[128:], y=y+1)
    with pytest.raises(AssertionError):
        run(audit.person)


def test_all_registered_comparisons_and_export():
    names = [*score.CONVENTIONAL, 'sparse', *[f'model{i}' for i in range(30)], 'pooled']
    methods = field(names, protocol=214)[0]
    rng = np.random.default_rng(123)
    old = rng.uniform(.5, 1., size=(4, 6, len(methods)))
    row = dict(methods=methods, pools=list('baaa'), donors=list('abcd'),
               marker_scores=old, scores=old.mean(1))
    extra = rng.uniform(.4, .9, size=(4, 2))
    new = rng.uniform(.5, .8, size=(4, 6, 4))
    shuffled = rng.uniform(.6, 1., size=(4, 1000))
    saved = score.summarize(row, extra, new, shuffled, draws=32, marker_draws=16)
    verified = audit.site(row, saved, extra, new, shuffled, draws=32, marker_draws=16)
    assert verified['primary']['verified_fixed_rivals'] == 7321
    assert verified['batch']['sizes'] == [3, 1]
    assert verified['conventional']['competitors'] == 780
    assert verified['by_marker']['CD4']['competitors'] == 7319
    table = audit.table({label: saved for label in score.SITES})
    rows = list(csv.DictReader(table.splitlines()))
    assert len(rows) == 28 and {r['nominee'] for r in rows} == {'adaptive'}
    assert {r['endpoint'] for r in rows} == {
        'primary', 'batch', 'conventional', 'assignment', 'vs_pooled', 'vs_common',
        'vs_fixed', 'vs_sparsity', *score.TARGETS}
    saved['direct']['fixed']['gain'] += .1
    with pytest.raises(AssertionError):
        audit.site(row, saved, extra, new, shuffled, draws=32, marker_draws=16)
