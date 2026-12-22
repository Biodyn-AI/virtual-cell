"""Sequence identity, energy costs and entry-point contract for the expanded translation load."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
pytest.importorskip('libsbml')
import simulate_ieg_translation_metabolism as finite


def test_expanded_chains_have_verified_reference_pairs_and_unique_native_sources():
    chains = finite.extra_chain_references()
    assert set(chains) == {'ATR','EIF4EBP1','GRB2','MAPK1','RPS6KA4','TNFRSF10A'}
    assert chains['ATR']['residues'] == 2644 and chains['GRB2']['residues'] == 217
    assert len({v[0] for v in finite.EXTRA_REACTIONS.values()}) == len(chains)
    for gene, ref in chains.items():
        assert ref['identical_MANE_Select_RefSeq_Ensembl'][0].startswith('NP_')
        assert ref['per_chain'] == finite.chain_cost(ref['residues'])
        assert len(ref['sequence_sha256']) == 64
        assert gene in finite.EXTRA_REACTIONS


def test_extra_chain_meters_charge_only_their_own_births():
    if not (ROOT/finite.energy.RAW).is_file():
        pytest.skip('Verified finite baseline is stored on the server')
    with np.load(ROOT/finite.energy.RAW, allow_pickle=False) as baseline:
        start = baseline['fine_baseline_states'][:,-1]
    chains = {'DUSP6':381, 'FOS':380, 'MYC':454,
              **{g:r['residues'] for g,r in finite.extra_chain_references().items()}}
    initial = np.r_[start, np.zeros(len(chains)-1)]
    rates = {g:(i+1)*1e-23 for i,g in enumerate(chains)}
    params, volume = finite.core.nominal_parameters(), 5.25e-12
    rhs = lambda load: finite.finite_rhs(params, lambda seconds: rates, volume, chains, load)(0., initial)
    full, single = rhs(True), rhs(False)
    np.testing.assert_allclose(full[28:], [60.*r for r in rates.values()], rtol=1e-14)
    np.testing.assert_array_equal(single[29:], np.zeros(8))
    delta = full - single
    for names, key in [(('ATP','AMP','PPi_accounting'),'ATP_to_AMP'), (('NTP','NDP','Phosphate'),'GTP_to_GDP')]:
        debit = sum(60.*rates[g]*finite.chain_cost(n)[key]/volume for g,n in chains.items() if g!='DUSP6')
        np.testing.assert_allclose([delta[finite.NAMES.index(n)] for n in names], [-debit, debit, debit], rtol=1e-10)


def test_observers_expose_each_unique_protein_source_and_reject_lumped_pools():
    from simulate_dusp6_feedback import finite_protein_selection
    from vhcell.ieg_protein import NATIVE_COLUMNS
    assert {g:NATIVE_COLUMNS[g] for g in ('ATR','EIF4EBP1','GRB2')} == {'ATR':'ATR','EIF4EBP1':'EIF4EBP1','GRB2':'G2'}
    assert finite_protein_selection('DUSP6,GRB2,ATR', expanded=True) == ('GRB2,ATR', True)
    for pooled in ('MAPK1','RPS6KA4','TNFRSF10A'):
        with pytest.raises(ValueError):
            finite_protein_selection(pooled, expanded=True)


def test_saved_full_model_run_matches_instantiated_reactions_and_closed_stocks():
    import json
    receipt = json.loads((ROOT/'results/flat90_nine_gene_48h_funding.json').read_bytes())
    assert receipt['signaling_states'] == 1198 and receipt['metabolic_states'] == 37
    assert receipt['minutes'][0] == 0 and receipt['minutes'][-1] == 2880
    for arm in ('EGF','vehicle'):
        checks = receipt['cases'][arm]
        assert checks['native_gross_flux_max_relative_error'] < 1e-12
        assert 0 < checks['end_NTP_mM'] < 4.27
        assert checks['max_meter_relative_error'] < 1e-5
        assert checks['max_NTP_error_M'] < 1e-10
        assert set(checks['elongation_demand_mM_by_gene']) == set(finite.GENES) | set(finite.EXTRA_REACTIONS)
