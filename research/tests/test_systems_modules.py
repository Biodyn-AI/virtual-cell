"""Synthetic scope, temporal phase and graph checks for study 605."""
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from scripts.systems_modules_issue import source_training
from vhcell.systems_modules import METHODS, predict, neighborhoods


def example():
    rng = np.random.default_rng(984)
    genes = [f'g{k:02d}' for k in range(24)]
    d = rng.choice([0., .5, -1.], size=(24, 4))
    d[:, 0] = rng.choice([-1., 1.], size=24)
    p = np.array([[1., -1.], [.5, 0.], [1., 1.], [0., 0.]])
    evidence = SimpleNamespace(
        transcription={(f'r{j}', genes[i]): d[i, j] for i, j in zip(*np.nonzero(d))},
        signaling={(f's{j}', f'r{i}'): p[i, j] for i, j in zip(*np.nonzero(p))},
    )
    first = rng.standard_normal((24, 3))*.11
    second = rng.standard_normal((24, 4))*.1
    first[:6] += [[.9, 1.4, -.4]]
    second[:6] += [[.4, 1., -.3, -.9]]
    first[2, 0] = np.nan
    second[3, -1] = np.nan
    first[10] = second[10] = np.nan
    return genes, evidence, [(genes, [30, 60, 120], first), (genes, [20, 40, 120, 240], second)], d, p


def unit(x):
    return x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-12)


def dense_nominee(d, p, training, minutes):
    """Rebuild the nominal projection by explicit pairs and augmented least squares."""
    profiles = unit(np.column_stack([unit(d), .5*unit(d)@unit(p)]))
    n = len(d)
    order = np.random.default_rng(605).permutation(n)
    times = np.array([20., 30., 40., 60., 120., 240.])
    size = len(times)
    result = np.zeros((n, len(minutes)))
    for split in [0, 1]:
        train = order[split::2]
        test = order[1-split::2]
        observations = [[] for _ in range(n)]
        scales = []
        for _, ticks, values in training:
            for t, v in zip(ticks, values.T):
                mu = np.nanmedian(v[train])
                scales.append(np.nanmedian(abs(v[train]-mu))/.67449)
                for i in np.flatnonzero(np.isfinite(v)):
                    observations[i].append((times.tolist().index(t), np.clip(v[i]-mu, -3., 3.),
                                            size/(2*len(ticks))))
        scale = max(.05, np.median(scales))
        x = np.zeros((len(train), size))
        for k, i in enumerate(train):
            for j in range(size):
                records = [(v, w) for t, v, w in observations[i] if t == j]
                if records:
                    values, weights = zip(*records)
                    x[k, j] = np.average(values, weights=weights)
        gram = profiles[train] @ profiles[train].T
        degrees = abs(profiles[train]) @ abs(profiles[train]).T
        np.fill_diagonal(gram, 0.)
        np.fill_diagonal(degrees, 0.)
        degree = np.maximum(1., degrees.sum(1))
        graph = gram/np.sqrt(np.outer(degree, degree))
        assert np.max(abs(np.linalg.eigvalsh(graph))) <= 1.+1.e-12
        score, basis = np.linalg.eigh(x.T@graph@x)
        positive = basis@np.diag(np.maximum(score, 0.))@basis.T
        covariance = (x.T@x)/np.sum(x**2)
        if np.trace(positive) > 1.e-12*np.sum(x**2):
            covariance += positive/np.trace(positive)
        knots = np.r_[0., times]
        penalty = np.zeros((size-1, size+1))
        for i in range(1, size):
            r = (knots[i]-knots[i-1])/(knots[i+1]-knots[i-1])
            penalty[i-1, i-1:i+2] = [r-1., 1., -r]
        h = np.linalg.inv(np.eye(size)+.5*penalty[:, 1:].T@penalty[:, 1:])
        _, vectors = np.linalg.eigh(h@covariance@h.T)
        u = vectors[:, -2:]
        for i in test:
            if not observations[i]:
                continue
            indices, y, w = map(np.array, zip(*observations[i]))
            design = np.vstack((u[indices]*np.sqrt(w[:, None]), np.eye(2)*np.sqrt(.1)))
            coef = np.linalg.lstsq(design, np.r_[y*np.sqrt(w), 0., 0.], rcond=None)[0]
            curve = u@coef
            weights = profiles[i]@profiles[train].T
            peer = weights@x / max(1., (np.abs(profiles[train])@abs(profiles[i])).sum())
            error = np.sum(w*(y-curve[indices])**2)
            variance = (scale**2 + error/max(1., sum(w)-2.))*.5
            concordance = (curve@peer)/np.sqrt((curve@curve)*(peer@peer+scale**2))
            factor = max(0., 1.-(4.-2.*concordance)*variance/np.sum(w*curve[indices]**2))
            result[i] = factor*np.interp(minutes, knots, np.r_[0., curve])
    return result


def test_nominee_against_independent_direct_calculation():
    genes, evidence, training, d, p = example()
    minutes = [0., 5., 25., 37., 90., 120., 180., 240., 500.]
    oracle = dense_nominee(d, p, training, minutes)
    assert np.abs(oracle).max() > .1
    audit = {}
    predictions = predict(evidence, training, genes, minutes, checks=audit)
    np.testing.assert_allclose(predictions['modules'], oracle, atol=1e-10, rtol=0.)
    assert tuple(predictions) == METHODS and len(METHODS) == 9
    assert audit['graph_gap'] < 1.e-10 and audit['ridge_gap'] < 1.e-10
    for v in predictions.values():
        assert v.dtype == np.float64 and v.shape == oracle.shape
        np.testing.assert_array_equal(v[:, 0], 0.)
        np.testing.assert_array_equal(v[:, -2], v[:, -1])
        np.testing.assert_array_equal(v[10], 0.)
    for name in ('module_scramble', 'module_unsigned', 'module_pca', 'module_modes'):
        assert np.max(abs(predictions[name]-predictions['modules'])) > .00001


def test_diagonal_removal_even_for_signed_cancellation_and_isolated_genes():
    train = csr_matrix(unit(np.array([[1., 1., 0.], [1., -1., 0.], [0., 0., 1.]])))
    held = csr_matrix(np.array([[0., 0., -1.]]))
    curves = np.array([[.4, -.1], [1., .3], [2., .7]])
    covariance, neighbor, gap = neighborhoods(train, held, curves, verify=True)
    np.testing.assert_allclose(covariance, 0., atol=1e-12)
    np.testing.assert_allclose(neighbor[0], -curves[2], atol=1e-12)
    assert gap < 1.e-12


def test_companion_in_projection_half_cannot_affect_gene():
    genes, evidence, training, _, _ = example()
    held = np.random.default_rng(605).permutation(len(genes))[::2]
    original = predict(evidence, training, genes, [5., 45., 100.])
    for _, _, y in training:
        y[held[1:]] = 5.
    changed = predict(evidence, training, genes, [5., 45., 100.])
    for name in METHODS:
        np.testing.assert_array_equal(original[name][held[0]], changed[name][held[0]])


def test_lexical_alignment_and_source_only_assay_scale():
    genes, evidence, training, _, _ = example()
    times = [120., 10., 37.]
    first = predict(evidence, training[:1], genes, times)
    names, ticks, values = training[0]
    augmented = (list(reversed(names))+['other'], ticks,
                 np.vstack((values[::-1], np.full(len(ticks), 50.))))
    second = predict(evidence, [augmented], genes[::-1], times[::-1])
    for name in METHODS:
        np.testing.assert_allclose(first[name], second[name][::-1, ::-1], atol=1.e-12)
    order = np.random.default_rng(605).permutation(len(genes))
    median = np.nanmedian(values[order[::2], -1])
    i = next(i for i in order[1::2] if np.isfinite(values[i, -1]))
    assert first['module_time'][i, 0] == pytest.approx((values[i, -1]-median)*.5)


def test_zero_curves_and_absent_signals():
    genes, evidence, training, _, _ = example()
    evidence.signaling = {}
    for _, _, y in training:
        y[:] = 0.
    for curves in predict(evidence, training, genes, [0., 20., 120.]).values():
        np.testing.assert_array_equal(curves, 0.)


def test_input_validation():
    genes, evidence, training, _, _ = example()
    for bad in ([], training*2, [(genes, [1.], training[0][-1])],
                [(genes, [1., 1., 2.], training[0][-1])],
                [(genes, [1., 2., 3.], np.full_like(training[0][-1], np.inf))]):
        with pytest.raises(ValueError):
            predict(evidence, bad, genes, [10.])
    for minutes in ([], [np.nan], [-.5]):
        with pytest.raises(ValueError):
            predict(evidence, training, genes, minutes)
    with pytest.raises(ValueError):
        predict(evidence, training, genes+genes[:1], [10.])


@pytest.mark.parametrize('receiver', ['Kiselev', 'Weizmann'])
def test_only_opposite_source_files_exist(tmp_path, receiver):
    design = {}
    hashes = {}
    (tmp_path/'score_only').mkdir()
    sources = []
    for series, program in [('GSE33538','Weizmann'), ('GSE53405','Weizmann'), ('GSE69822','Kiselev')]:
        design[series] = dict(lab=program, genes=['A','B','C'], minutes=[15., 30.])
        if program != receiver:
            path = tmp_path/'score_only'/(series+'.npz')
            np.savez(path, genes=['A','B','C'], minutes=[15.,30.], log2fc=np.arange(6.).reshape(3,2))
            hashes['score_only/'+path.name] = sha256(path.read_bytes()).hexdigest()
            sources.append(series)
    train, held, training = source_training(tmp_path, design, hashes, receiver, ['C','A'])
    assert train == sorted(sources) and set(held) == set(design)-set(train)
    assert all(design[k]['lab'] == receiver for k in held)
    for names, _, values in training:
        np.testing.assert_array_equal(names, ['C','A'])
        np.testing.assert_array_equal(values, [[4.,5.],[0.,1.]])
    design['GSE53405']['lab'] = 'Kiselev'
    with pytest.raises(ValueError):
        source_training(tmp_path, design, hashes, receiver, ['C','A'])
