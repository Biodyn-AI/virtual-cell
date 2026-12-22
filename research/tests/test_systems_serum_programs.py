"""Synthetic tests only. No original annotation or assay files required."""
import json

import numpy as np
import pytest
from scipy import sparse

from scripts import systems_serum_programs as programs


def fixture():
    rng = np.random.default_rng(42)
    values = rng.integers(-2, 4, (45, 19)).astype(float)
    values[values == 1] = 0.
    values[5] = 0.
    values[:, 1] = 0.
    return values


def direct(values, k):
    mask = np.any(values != 0, axis=1)
    x = values[mask] / np.linalg.norm(values[mask], axis=1)[:, None]
    x -= x.mean(0)
    _, singular, vectors = np.linalg.svd(x, full_matrices=False)
    scores = np.zeros((len(values), k))
    for j, v in enumerate(vectors[:k]):
        if v[np.argmax(abs(v))] < 0:
            v = -v
        scores[mask, j] = x @ v
    return scores, singular[:k]**2, sum(singular[:k]**2)/sum(singular**2)


@pytest.mark.parametrize("counts", [False, True])
def test_dense_svd_and_orientation(counts):
    source = fixture()
    if counts:
        source = abs(source)
    raw = sparse.csr_matrix(source)
    degree, features, info = programs.program(raw, counts=counts)
    expected, eigen, fraction = direct(np.log1p(source) if counts else source, 10)
    np.testing.assert_array_equal(degree, np.log1p(np.count_nonzero(source, axis=1)))
    np.testing.assert_array_equal(source, raw.toarray())
    np.testing.assert_allclose(features, expected, atol=1e-10)
    np.testing.assert_allclose(info['eigenvalues'][:10], eigen, atol=1e-10)
    assert info['fraction'] == pytest.approx(fraction)
    assert info['supported'] == 44
    assert np.all(features[5] == 0.)
    assert features.dtype == degree.dtype == np.float64


def test_row_scale_empty_support_and_permutation():
    x = fixture()
    _, a, _ = programs.program(sparse.csr_matrix(x))
    np.testing.assert_array_equal(a, programs.program(sparse.csr_matrix(x))[1])
    y = np.vstack([np.linspace(.1, 5, len(x))[:, None] * x, np.zeros((8, 19))])
    _, b, _ = programs.program(sparse.csr_matrix(y[::-1]))
    np.testing.assert_allclose(a, b[::-1][:len(x)], atol=1e-10)


def test_no_hidden_sign_cancellation_or_scale_in_degree():
    x = fixture()
    x[0] = 0.
    x[0, :2] = [-10., 10.]
    x[1] = -x[0]
    degree, scores, _ = programs.program(sparse.csr_matrix(x))
    assert degree[0] == degree[1] == np.log1p(2.)
    assert not np.allclose(scores[0], scores[1])


@pytest.mark.parametrize("x", [np.eye(20), np.ones((50, 23)), np.ones((40, 4)),
                                np.zeros((30, 20)), np.full((40, 20), np.inf)])
def test_bad_rank_tie_and_invalid_inputs(x):
    with pytest.raises(ValueError):
        programs.program(sparse.csr_matrix(x))


def test_count_input_has_no_signs():
    with pytest.raises(ValueError):
        programs.program(sparse.csr_matrix(fixture()), counts=True)


@pytest.mark.parametrize("problem", ["duplicate", "hole", "short", "unapproved", "nonfinite"])
def test_shape_and_disabled_rows(problem):
    packet = dict(genes=np.array(['a', 'b', 'c']), degree=np.zeros((3, 4)), embedding=np.zeros((3, 40)))
    programs.validate(packet, 3)
    if problem == 'duplicate':
        packet['genes'][1] = 'a'
    if problem == 'hole':
        packet['embedding'][1, 25] = .2
    if problem == 'short':
        packet['degree'] = packet['degree'][:, :3]
    if problem == 'unapproved':
        packet['other'] = np.zeros(3)
    if problem == 'nonfinite':
        packet['degree'][0, 0] = np.nan
    with pytest.raises(ValueError):
        programs.validate(packet, 3)


def test_loader_verifies_source_receipt_and_output_bytes(tmp_path, monkeypatch):
    folder = tmp_path / programs.FOLDER / 'issued'
    folder.mkdir(parents=True)
    trusted = tmp_path / 'reference.json'
    monkeypatch.setattr(programs, 'REFERENCE', trusted)
    payload = folder / 'programs.npz'
    np.savez(payload, genes=np.array([f'g{i:05}' for i in range(19301)]),
             degree=np.zeros((19301, 4)), embedding=np.zeros((19301, 40)))
    receipt = folder / 'issued.json'
    receipt.write_text(json.dumps(dict(study=758, plan=programs.PLAN, source=programs.SOURCE,
                                       files={'programs.npz': programs.digest(payload)})))
    trusted.write_bytes(receipt.read_bytes())
    assert programs.load_programs(tmp_path)['embedding'].shape == (19301, 40)
    receipt.write_text('{}')
    with pytest.raises(ValueError):
        programs.load_programs(tmp_path)
    receipt.write_bytes(trusted.read_bytes())
    with payload.open('ab') as out:
        out.write(b'changed')
    with pytest.raises(ValueError):
        programs.load_programs(tmp_path)
