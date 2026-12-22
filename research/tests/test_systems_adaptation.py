"""Synthetic stability checks, with no measured stimulation responses."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import expm

from vhcell.systems_adaptation import MODES, compile_network, simulate


def fixture():
    # A and B have strong mutual excitation. Incoming feedback to a clamp is ignored.
    return SimpleNamespace(
        signaling={('MAPK1', 'A'): 1., ('B', 'A'): 1., ('A', 'B'): 1.,
                   ('B', 'MAPK1'): 1., ('AKT1', 'C'): -1., ('A', 'E'): -1.},
        transcription={('A', 'Y'): 1., ('C', 'V'): 1., ('E', 'Z'): 1.,
                       ('MAPK3', 'J'): .5, ('AKT2', 'J'): .5, ('MAPK1', 'D'): .25},
        rna_minutes={'Y': 20.}, spans={'Y': 16000, 'Z': 2000000},
        protein_minutes={'Y': 40.},
    )


def test_stable_row_budget_and_signed_fractional_complex_priors():
    net = compile_network(fixture())
    i = net.nodes.index
    j = net.genes.index
    assert net.genes == ('D', 'J', 'V', 'Y', 'Z')
    assert net.signal[i('MAPK1')].nnz == 0
    assert net.signal[i('A'), i('MAPK1')] == net.signal[i('A'), i('B')] == .5
    assert net.signal[i('B'), i('A')] == .65
    assert net.signal[i('E'), i('A')] == -.65
    assert net.signal[i('C'), i('AKT1')] == -1.
    assert net.transcription[j('D'), i('MAPK1')] == .25
    assert net.transcription[j('J'), i('AKT2')] == .5
    assert net.delay[j('Z')] == 120.
    direct = compile_network(fixture(), 'direct_only')
    assert direct.signal[i('A'), i('B')] == 0.
    assert direct.signal[i('A'), i('MAPK1')] == .5
    for mode in MODES:
        altered = compile_network(fixture(), mode)
        assert altered.max_recurrent <= .65 + 1.e-12
        assert altered.max_signal <= 1.+1.e-12
        assert altered.max_transcription <= 1.+1.e-12


def test_two_node_positive_cycle_matches_independent_matrix_exponential():
    # A, B, slow A, precursor, RNA, protein and the constant MAPK1 drive.
    system = np.zeros((7, 7))
    system[0, [0, 1, 6]] = [-.25, .125, .125]
    system[1, [0, 1]] = [.65/4., -.25]
    system[2, [0, 2]] = [1./45., -1./45.]
    system[3, [0, 2, 3]] = [.1, -.1, -.1]
    system[4, [3, 4]] = np.log(2.)/20.*np.array([1., -1.])
    system[5, [4, 5]] = np.log(2.)/40.*np.array([1., -1.])
    times = [0., 5., 20., 45., 100., 200.]
    driver = [[0., 2., 0.], [200., 2., 0.]]
    exact = np.array([expm(system*t)[4:6, -1] for t in times])
    errors = []
    for mode in ('full', 'half_step'):
        out = simulate(fixture(), times, driver, mode)
        index = out['genes'].tolist().index('Y')
        curves = np.column_stack([out[key][:, index] for key in ('rna', 'protein')])
        errors.append(np.max(np.abs(curves-exact)))
    assert errors[0] < .001 and errors[1] < .3*errors[0]


def test_adaptation_and_washout_under_persistent_recurrent_excitation():
    times = [0., 20., 60., 120., 300., 2000.]
    held = [[0., 2., 0.], [2000., 2., 0.]]
    washout = [[0., 2., 0.], [100., 2., 0.], [101., 0., 0.], [2000., 0., 0.]]
    adaptive = simulate(fixture(), times, held)
    y = adaptive['genes'].tolist().index('Y')
    static = simulate(fixture(), times, held, 'nonadaptive')
    after = simulate(fixture(), times, washout)
    unadapted = simulate(fixture(), times, washout, 'nonadaptive')
    steady = .5/(1.-.5*.65)
    for key in ('rna', 'protein'):
        assert adaptive[key][:, y].max() > .01
        assert abs(adaptive[key][-1, y]) < 1.e-11
        assert abs(static[key][-1, y]-steady) < 1.e-10
        assert abs(after[key][-1, y]) < 1.e-11
        assert abs(unadapted[key][-1, y]) < 1.e-11
    assert after['rna'][:, y].min() < 0.


def test_reversal_zero_input_timing_and_branch_superposition():
    times = np.array([0., .3, 2., 20., 45., 120.])
    driver = np.array([[0., 0., 0.], [.25, -2., 1.], [1., 2., .8], [37., 2., 1.], [120., 1., .4]])
    original = driver.copy()
    full = simulate(fixture(), times, driver)
    reverse = simulate(fixture(), times, driver*[1., -1., -1.])
    zero = simulate(fixture(), times, driver, 'zero')
    erk = simulate(fixture(), times, driver, 'no_akt')
    akt = simulate(fixture(), times, driver, 'no_erk')
    np.testing.assert_array_equal(original, driver)
    np.testing.assert_array_equal(full['minutes'], times)
    for k in ('rna', 'protein'):
        assert full[k].shape == (6, 5) and full[k].dtype == np.float64
        np.testing.assert_array_equal(zero[k], 0.)
        np.testing.assert_array_equal(full[k], -reverse[k])
        np.testing.assert_allclose(full[k], erk[k]+akt[k], atol=1e-14, rtol=0.)
        assert full[k][3, 2] < 0. and full[k][3, 3] > 0. and full[k][3, 4] < 0.


def test_transcription_row_shuffle_preserves_universal_clocks_and_is_reproducible():
    evidence = fixture()
    evidence.spans = evidence.rna_minutes = evidence.protein_minutes = {}
    driver = [[0., 0., 0.], [7., 2., 3.], [20., 2., 3.]]
    original = simulate(evidence, [0., 20.], driver)
    shuffled = simulate(evidence, [0., 20.], driver, 'shuffle_targets')
    permutation = np.random.default_rng(601).permutation(5)
    for key in ('rna', 'protein'):
        np.testing.assert_array_equal(original[key][:, permutation], shuffled[key])


def test_direct_only_fractional_inhibition_and_all_mode_shapes():
    evidence = fixture()
    evidence.signaling = {}
    evidence.transcription = {('MAPK1', 'A'): 1., ('MAPK1', 'B'): -.5}
    for mode in MODES:
        out = simulate(evidence, [0., 5., 20.], [[0., 1., 0.], [20., 1., 0.]], mode)
        for key in ('rna', 'protein'):
            assert out[key].shape == (3, 2) and np.isfinite(out[key]).all()
            np.testing.assert_array_equal(out[key][0], 0.)
            if mode != 'shuffle_targets':
                np.testing.assert_array_equal(out[key][:, 0], -2*out[key][:, 1])


def test_invalid_clocks_edges_and_modes_rejected():
    times, driver = [0., 2.], [[0., 0., 0.], [2., 1., 1.]]
    for bad in ([2.], [0., 1., 1.], [0., 3.], [0., np.nan], [0., -1.]):
        with pytest.raises(ValueError):
            simulate(fixture(), bad, driver)
    for bad in (driver[::-1], [[0., 0.]], [[0., 0., 0.], [2., 0., np.inf]]):
        with pytest.raises(ValueError):
            simulate(fixture(), times, bad)
    with pytest.raises(ValueError):
        simulate(fixture(), times, driver, 'invalid')
    for field in ('rna_minutes', 'protein_minutes', 'spans', 'transcription', 'signaling'):
        evidence = fixture()
        mapping = getattr(evidence, field)
        mapping[next(iter(mapping))] = np.nan
        with pytest.raises(ValueError):
            simulate(evidence, times, driver)


def test_issued_driver_is_pinned_before_parsing(tmp_path):
    from scripts.systems_adaptation_issue import read_inputs

    (tmp_path/'issued').mkdir()
    (tmp_path/'issued'/'drivers.json').write_text('not a driver')
    with pytest.raises(ValueError, match='drivers.json'):
        read_inputs(tmp_path)
