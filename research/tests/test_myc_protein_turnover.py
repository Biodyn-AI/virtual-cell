"""Nuclear concentrations and whole-cell copy fluxes obey distinct volume factors."""
from math import log
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_myc_protein_turnover import protein_balance


def test_nuclear_loss_uses_reaction_volume_and_birth_is_an_amount_flux():
    summary = protein_balance(protein_nM=3., cytoplasm_L=2.e-12, nucleus_L=1.e-12,
                              birth_cytoplasm_nM_per_s=.2, loss_coefficient_per_s=.1)
    assert summary['effective_loss_per_s'] == pytest.approx(.2)
    assert summary['half_life_min'] == pytest.approx(log(2) / (.2 * 60))
    expected_copies = 3.e-9 * 1.e-12 * 6.02214076e23
    assert summary['initial_copies'] == pytest.approx(expected_copies)
    assert summary['degradation_copies_per_s'] == pytest.approx(expected_copies * .2)
    assert summary['production_copies_per_s'] == pytest.approx(.2e-9 * 2.e-12 * 6.02214076e23)
    assert summary['fixed_input_equilibrium_nM'] == pytest.approx(2.)


def test_saved_full_chase_recovers_analytic_half_life_and_preserves_assay_identity():
    import json
    from math import exp

    root = Path(__file__).resolve().parents[1]
    audit = json.loads((root / 'results/myc_protein_turnover_audit.json').read_text())
    assert audit['observable'] == {'cMyc': 1.}
    assert audit['floating_states'] == 1198
    assert audit['endogenous_control']['doi'] == '10.1038/emboj.2008.279'
    assert audit['endogenous_control']['half_life_min'] == 20
    half_life = audit['balance']['half_life_min']
    assert half_life == pytest.approx(10.)
    for time, fold in zip(audit['chase']['minutes'], audit['chase']['fold']):
        assert fold == pytest.approx(exp(-log(2.)*time/half_life), abs=1.e-7)
    estimate = audit['ly_engineered_unactivated']
    assert estimate['accession'] == 'P01106' and estimate['copies_per_cell'] == 6611
    assert all(block['turn'] < 0 for block in estimate['basal_turnover_fit_blocks'])
