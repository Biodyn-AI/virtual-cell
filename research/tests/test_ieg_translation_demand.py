"""Test continuous birth integration, resource convention and source verification."""
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from vhcell.ieg_translation_demand import integrate_births, chain_cost


def test_cumulative_integral_is_in_mol_and_ignores_existing_stock():
    # m(t) = 2 + t, EIF4E = Km = 4, k = 3/s, volume = 5 pL.
    sol = solve_ivp(lambda t, y: [1., 0., 0.], [0, 9], [2., 4., 999.],
                    method='BDF', rtol=1e-9, atol=1e-12, dense_output=True)
    constants = {'G': {'mRNA': 'm_G', 'kappa': 3., 'Km': 4., 'source_volume_L': 5e-12}}
    grid = np.array([0., 3., 9.])
    integrated = integrate_births(sol.sol, ['m_G', 'EIF4E', 'free_protein'], constants, grid, 4)
    expected = 1.5 * 5e-21 * (2*grid + grid**2/2)
    np.testing.assert_allclose(integrated['G'], expected, rtol=1e-11, atol=0.)


def test_complete_chain_counts_charging_and_interresidue_elongation():
    assert chain_cost(1) == {'ATP_to_AMP': 1, 'GTP_to_GDP': 0}
    assert chain_cost(380) == {'ATP_to_AMP': 380, 'GTP_to_GDP': 758}
    for invalid in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            chain_cost(invalid)


def test_audited_source_laws_and_volumes():
    pytest.importorskip('libsbml')
    from run_ieg_translation_demand import audit_laws
    path = ROOT / 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
    if not path.is_file():
        pytest.skip("The pinned model is stored on the server")
    source = path.read_text()
    laws = audit_laws(source)
    assert [laws[gene]['product'] for gene in ('DUSP6', 'FOS', 'MYC')] == ['MKP3', 'cFos', 'cMyc']
    assert all(law['source_volume_L'] == 5.25e-12 for law in laws.values())
    assert laws['MYC']['product_compartment'] == 'Nucleus'
    with pytest.raises(ValueError):
        audit_laws(source.replace('k100_1', 'k_different_FOS'))


def test_isoform_envelope_does_not_assume_fixed_egf_vehicle_mixture():
    from vhcell.ieg_translation_demand import mixture_contrast_bounds
    bounds = mixture_contrast_bounds(np.array([0., 2.]), np.array([0., 1.]), [4, 10])
    np.testing.assert_equal(bounds['ATP_to_AMP_mol']['lower'], [0., -2.])
    np.testing.assert_equal(bounds['ATP_to_AMP_mol']['upper'], [0., 16.])
    np.testing.assert_equal(bounds['GTP_to_GDP_mol']['lower'], [0., -6.])
    np.testing.assert_equal(bounds['GTP_to_GDP_mol']['upper'], [0., 30.])
