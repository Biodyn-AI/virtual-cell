from hashlib import sha256
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
pytest.importorskip('libsbml')
from fit_erk_rna_response import background
from simulate_ieg_translation_metabolism import EXTRA_REACTIONS, funding_inputs, load_reference_ledger
from run_ieg_translation_demand import audit_laws
from vhcell.protected_4ebp1_profile import PROTECTED_SHA, SCALES, protected_flat90
from vhcell.rna_regulation_profiles import build_research_profile


def test_protected_export_reproduces_frozen_model_and_nine_gene_ledger(tmp_path, monkeypatch):
    if not (ROOT/'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').exists():
        pytest.skip('Authoritative full model is on the server')
    import simulate_dusp6_feedback as cli
    selected = background()
    flat90, _ = build_research_profile(selected, 'flat90', ROOT/'results')
    protected, evidence = protected_flat90(flat90, ROOT/'results')
    assert evidence['sbml_sha256'] == sha256(protected.encode()).hexdigest() == PROTECTED_SHA
    initial = audit_laws(flat90, EXTRA_REACTIONS)
    laws, _, _, _ = funding_inputs(protected, load_reference_ledger()[0], reference_sbml=selected, expanded=True)
    assert laws['EIF4EBP1']['kappa'] == pytest.approx(initial['EIF4EBP1']['kappa']*SCALES['EIF4EBP1_birth'], rel=1e-14)
    assert all(laws[g] == row for g, row in initial.items() if g != 'EIF4EBP1')
    with pytest.raises(ValueError, match='flat90'):
        protected_flat90(selected, ROOT/'results')
    out = tmp_path/'protected.xml'
    monkeypatch.setattr(sys, 'argv', ['simulate_mcf10a.py','--rna-regulation','flat90',
                                     '--protein-feedback','protected-4ebp1','--export-sbml',str(out)])
    cli.main(select_egf_profile=True)
    assert out.read_text() == protected


def test_protected_profile_rejects_incompatible_rna_context(tmp_path, monkeypatch):
    import simulate_dusp6_feedback as cli
    output = tmp_path/'wrong.xml'
    monkeypatch.setattr(sys, 'argv', ['simulate_mcf10a.py','--rna-regulation','pooled',
                                     '--protein-feedback','protected-4ebp1','--export-sbml',str(output)])
    with pytest.raises(SystemExit):
        cli.main(select_egf_profile=True)
    assert not output.exists()


def test_independent_ledger_rejects_incorrect_gene_specific_charge():
    import numpy as np
    from audit_rna_profile_funding import verify_reported_costs
    births = {'EIF4EBP1': np.array([0., 1e-20, 2e-20])}
    reference = {'EIF4EBP1': {'per_chain': {'ATP_to_AMP': 118, 'GTP_to_GDP': 236}}}
    report = {g: {'gross_chain_birth_mol': b.copy(),
                  **{unit+'_mol': b*count for unit, count in reference[g]['per_chain'].items()}}
              for g,b in births.items()}
    assert verify_reported_costs(report, births, reference) == 0.
    report['EIF4EBP1']['ATP_to_AMP_mol'][1] *= 0.5
    with pytest.raises(ValueError, match='gene-specific'):
        verify_reported_costs(report, births, reference)
