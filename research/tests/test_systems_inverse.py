"""Synthetic-only tests of signed transcriptional inversion and transfer."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from vhcell.systems_inverse import fit, predict


GENES = ('D', 'A', 'C', 'B')


def fixture():
    evidence = SimpleNamespace(
        transcription={('F1', 'A'): 1., ('F1', 'B'): -.5, ('F2', 'B'): .5,
                       ('F2', 'C'): 1., ('F3', 'C'): .25, ('F1', 'D'): -1.,
                       ('F4', 'unused'): -1.},
        rna_minutes={'A': 20., 'B': 150., 'C': 1440.},
    )
    one = (GENES, [90., 0., 30., 70.],
           np.array([[np.nan, 0., np.nan, np.nan], [1., 0., .3, np.nan],
                     [-.1, 0., .2, .5], [.1, 0., -.2, .3]]))
    two = (['A', 'B', 'C', 'D', 'unused'], [30., 40., 110.],
           np.array([[.25, .6, .9], [np.nan, -.1, .2], [.4, .45, -.8],
                     [np.nan, np.nan, np.nan], [100., 100., 100.]]))
    return evidence, [one, two]


def dense_reference(evidence, training, minutes, shuffled, coupled):
    """Direct weighted least squares with one column per factor or private impulse."""
    reg = np.array([[1., 0., 0.], [-.5, .5, 0.], [0., 1., .25], [-1., 0., 0.]])
    reg /= np.linalg.norm(reg, axis=1, keepdims=True)
    if shuffled:
        reg = reg[np.random.default_rng(598).permutation(4)]
    if not coupled:
        reg[:] = 0.
    knots = [30., 40., 70., 90., 110.]
    nt = len(knots)

    def pulse(k, t, j):
        state = start = 0.
        for i, stop in enumerate(knots):
            duration = min(t, stop)-start
            if duration <= 0:
                break
            drive = float(i == j)
            state = drive + (state-drive)*math.exp(-k*duration)
            start = stop
        return state

    def row(g, t):
        i = ord(g)-ord('A')
        k = math.log(2.)/evidence.rna_minutes.get(g, 240.)
        norm = math.sqrt(sum(pulse(k, u, j)**2 for u in knots for j in range(nt))/nt)
        basis = [pulse(k, t, j)/norm for j in range(nt)]
        return np.kron(np.r_[reg[i], np.eye(4)[i]], basis)

    design = []
    rhs = []
    for symbols, times, curves in training:
        weight = math.sqrt(nt/(2*sum(t > 0 for t in times)))
        for g in GENES:
            for t, y in zip(times, curves[symbols.index(g)]):
                if t > 0 and np.isfinite(y):
                    design.append(weight*row(g, t))
                    rhs.append(y*weight)
    penalty = np.repeat([.5]*3 + [2.]*4, nt)
    coef, *_ = np.linalg.lstsq(np.vstack([design, np.diag(np.sqrt(penalty))]),
                              np.r_[rhs, np.zeros(len(penalty))], rcond=None)
    return np.array([[row(g, t)@coef for t in minutes] for g in GENES]), coef.reshape(-1, nt)


@pytest.mark.parametrize('shuffled,coupled', [(False, True), (True, True), (False, False)])
def test_full_augmented_system_including_both_effects(shuffled, coupled):
    evidence, training = fixture()
    minutes = [120., 0., 15., 35., 30., 91., 16., 16.]
    expected, coef = dense_reference(evidence, training, minutes, shuffled, coupled)
    model = fit(evidence, training, GENES, shuffled=shuffled, coupled=coupled)
    assert model.regulators == ('F1', 'F2', 'F3') and model.genes == tuple(sorted(GENES))
    assert model.relative_residual <= 1.e-8
    np.testing.assert_array_equal(model.knots, [30., 40., 70., 90., 110.])
    np.testing.assert_allclose(model.tf_drives, coef[:3], atol=1e-10, rtol=0.)
    np.testing.assert_allclose(model.residual_drives, coef[3:], atol=1e-10, rtol=0.)
    out = predict(evidence, training, GENES, minutes, shuffled=shuffled, coupled=coupled)
    assert out.dtype == np.float64 and out.shape == (4, len(minutes))
    np.testing.assert_allclose(out, expected, atol=1e-10, rtol=0.)
    np.testing.assert_array_equal(out[:, 1], 0.)
    np.testing.assert_array_equal(out[:, -1], out[:, -2])
    if not coupled:
        np.testing.assert_array_equal(out[0], 0.)
    elif not shuffled:
        assert np.any(out[0] != 0.)


def test_one_exact_clock_interval_and_endpoint_cap():
    evidence = SimpleNamespace(transcription={('TF', 'G'): 1.}, rna_minutes={'G': 60.})
    training = [(['G'], [60.], np.array([[3.]]))]
    result = predict(evidence, training, ['G'], [0., 30., 60., 250.], coupled=False)
    # One unit-response column with penalty two and target three gives coefficient one.
    np.testing.assert_allclose(result[0], [0., 2.*(1.-math.sqrt(.5)), 1., 1.], atol=1e-14)


@pytest.mark.parametrize('shuffled', [False, True])
def test_order_duplicate_assays_and_unobserved_columns(shuffled):
    evidence, training = fixture()
    names, times, y = training[0]
    original = y.copy()
    reference = predict(evidence, training[:1], GENES, [25., 100.], shuffled=shuffled)
    duplicate = predict(evidence, [training[0]]*2, GENES, [25., 100.], shuffled=shuffled)
    np.testing.assert_allclose(reference, duplicate, atol=1.e-12)
    permuted = (names[::-1], times[::-1]+[140.],
                np.column_stack((y[::-1, ::-1], np.full(len(names), np.nan))))
    out = predict(evidence, [permuted], GENES[::-1], [100., 25.], shuffled=shuffled)
    np.testing.assert_allclose(reference, out[::-1, ::-1], atol=1.e-12)
    np.testing.assert_array_equal(y, original)


def test_zero_input_and_irrelevant_measurements():
    evidence, training = fixture()
    names, times, y = training[1]
    y[:-1, :] = 0.
    np.testing.assert_array_equal(predict(evidence, [(names, times, y)], GENES, [15., 40.]), 0.)
    y[-1, :] *= 10000.
    np.testing.assert_array_equal(predict(evidence, training[1:], GENES, [15., 40.]), 0.)


@pytest.mark.parametrize('times', [[-1.], [np.nan], [np.inf], [], [[60.]]])
def test_no_invalid_requested_clock(times):
    evidence, training = fixture()
    with pytest.raises(ValueError):
        predict(evidence, training, GENES, times)


def test_invalid_training_and_evidence():
    evidence, training = fixture()
    names, times, y = training[0]
    for entries in ([], training*2, [(names, times, y.T[:2])], [(names, [1.]*4, y)],
                    [(names, times, y*0+np.nan)], [(names, times, np.full_like(y, np.inf))],
                    [('AABC', times, y)], [(names[:-1], times, y[:-1])]):
        with pytest.raises(ValueError):
            predict(evidence, entries, GENES, [10.])
    for names in ([], ['D', 'D'], ['unused'], ['A', 'UNKNOWN']):
        with pytest.raises(ValueError):
            predict(evidence, training, names, [10.])
    evidence.rna_minutes['A'] = 0.
    with pytest.raises(ValueError):
        predict(evidence, training, GENES, [10.])
    evidence.rna_minutes['A'] = 15.
    evidence.transcription['F1', 'A'] = np.nan
    with pytest.raises(ValueError):
        predict(evidence, training, GENES, [10.])
