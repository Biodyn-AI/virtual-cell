"""Reference nucleotide counts and the exact native RNA subsystem stay distinct."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

SPEC = importlib.util.spec_from_file_location('pten_transcription', Path(__file__).parents[1]/'scripts/audit_pten_transcription.py')
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_one_unambiguous_reference_only_and_explicit_t_to_u():
    record = audit.reference_fasta('>NM_example.1 description\nACGTAA\n', 'NM_example.1')
    assert record['base_counts'] == {'A': 3, 'C': 1, 'G': 1, 'U': 1}
    assert record['length'] == 6
    assert record['terminal_A_run_length'] == 2
    assert record['polyA_tail_inferred'] is False
    for text in ['ACGT', '>wrong.1\nACGT', '>NM_example.1\nACGN', '>NM_example.1\nACGT\n>other.1\nAAAA']:
        with pytest.raises(ValueError):
            audit.reference_fasta(text, 'NM_example.1')


@pytest.mark.parametrize('volume', [2., 5.])
def test_analytic_rna_and_gross_birth_match_independent_unequal_volume_rhs(volume):
    times = np.linspace(0, 20, 101)
    values = dict(total=3., active0=0., on=.25, off=.5, volume=volume,
                  transcription=.7, degradation=.1, rna0=4.)
    predicted = audit.rna_trajectory(times, **values)
    def rhs(t, state):
        active, rna, births = state
        return [(.25*(3-active)-.5*active)/volume, .7*active-.1*rna,
                .7*active*volume*1e-9]
    numeric = solve_ivp(rhs, (0, times[-1]), [0., 4., 0.], t_eval=times,
                        rtol=1e-11, atol=[1e-12, 1e-12, 1e-22])
    np.testing.assert_allclose(predicted['active_nM'], numeric.y[0], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(predicted['rna_nM'], numeric.y[1], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(predicted['gross_rna_birth_mol'], numeric.y[2], rtol=1e-9, atol=1e-20)
    assert predicted['native_switching_lambda'] == .75/volume


def test_stationary_gene_still_has_positive_gross_rna_turnover():
    times = np.array([0., 3., 10.])
    predicted = audit.rna_trajectory(times, total=3., active0=1., on=.25, off=.5,
        volume=2., transcription=.7, degradation=.1, rna0=7.)
    np.testing.assert_allclose(predicted['rna_nM'], 7.)
    np.testing.assert_allclose(predicted['gross_rna_birth_mol'], .7*times*2e-9)
    assert predicted['gross_rna_birth_mol'][-1] > 0


def test_equal_decay_and_switching_rates_have_finite_analytic_limit():
    predicted = audit.rna_trajectory([0., 1., 10.], total=3., active0=0., on=.25, off=.5,
        volume=5., transcription=.7, degradation=.15, rna0=0.)
    times = np.array([0., 1., 10.])
    expected = .7/.15*(-np.expm1(-.15*times))-.7*times*np.exp(-.15*times)
    np.testing.assert_allclose(predicted['rna_nM'], expected, rtol=1e-14, atol=1e-14)


def test_demand_uses_rna_births_once_and_keeps_each_nucleotide_distinct():
    counts = {'A': 3, 'C': 1, 'G': 1, 'U': 1}
    demand = audit.nucleotide_demand(counts, 2.)
    assert demand == {'ATP': 6., 'CTP': 2., 'GTP': 2., 'UTP': 2.}
    for invalid in [dict(counts, U=-1), dict(counts, U=.5), {'A': 1}]:
        with pytest.raises(ValueError):
            audit.nucleotide_demand(invalid, 2.)
    with pytest.raises(ValueError):
        audit.nucleotide_demand(counts, -1)
