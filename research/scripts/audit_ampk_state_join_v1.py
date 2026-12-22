"""Join-readiness evidence from accepted JSON profiles, never model/rate calls."""
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ['results/ampk_reference_static_profile_v1.json', 'results/sonntag_static_readiness_v1.json',
          'results/ampk_mtor_integration_gap_v1.json', 'results/ampk_amount_scale_constraints_v1.json']
SHA = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    pins = {n: SHA(ROOT/n) for n in INPUTS}
    ampk, sonntag, gap, scales = [json.loads((ROOT/n).read_text()) for n in INPUTS]
    unphosphorylated = ['AMPK', 'AMP_AMPK', 'ADP_AMPK', 'ATP_AMPK']
    phosphorylated = ['pAMPK', 'AMP_pAMPK', 'ADP_pAMPK', 'ATP_pAMPK']
    assert set(ampk['pools']['AMPK']) == set(unphosphorylated + phosphorylated)
    def projected(states):
        coefficients = Counter()
        for state in states: coefficients.update(ampk['derivative_coefficients'][state])
        return {key: value for key, value in sorted(coefficients.items()) if value}
    p_dot = projected(phosphorylated)
    assert p_dot == {**{'J'+str(i): 1 for i in range(7, 14)}, **{'J'+str(i): -1 for i in range(14, 18)}}
    assert projected(unphosphorylated) == {key: -value for key, value in p_dot.items()}
    def names(expression):
        return {n.id for n in ast.walk(ast.parse(expression, mode='eval')) if isinstance(n, ast.Name)}
    reporter = {key: sorted(names(ampk['flux_expressions'][key]) & set(phosphorylated)) for key in ('J18', 'J19', 'J20')}
    assert reporter == {'J18': ['pAMPK'], 'J19': ['AMP_pAMPK'], 'J20': ['ADP_pAMPK']}
    assert 'betaAMP' in names(ampk['flux_expressions']['J19'])
    ss = {s['id']: s for s in sonntag['species']}
    laws = {r['id']: r for r in sonntag['selected_source_reactions']}
    assert laws['reaction_23']['reactants'] == [['TSC1_TSC2_pT1462', 1.0]]
    assert laws['reaction_23']['products'] == [['TSC1_TSC2_pS1387', 1.0]]
    assert laws['reaction_24']['products'] == laws['reaction_23']['reactants']
    assert not {'EIF4EBP1', 'EIF4E', 'Raptor', 'RPTOR'} & set(ss)
    forms = {row[0]: row[1:] for row in gap['SPARCED_forms']}
    assert all(name in forms for name in ('pTSC2', 'TSC', 'TSC2_ppAKT', 'TSC2_ppERK', 'mTORC1active', 'S6K', 'pS6K', 'EIF4E'))
    assert len(gap['SPARCED_forms']) == 26 and len(gap['selected_laws']) == 28
    output = {'schema': 'vhcell.ampk_state_join_readiness.v1', 'input_sha256': pins,
        'producer_sha256': SHA(Path(__file__)),
        'Linden': {'source_commit': ampk['commit'], 'unphosphorylated': unphosphorylated,
            'phosphorylated': phosphorylated, 'P_dot_flux_coefficients': p_dot,
            'U_dot_is_negative_P_dot': True, 'binding_fluxes_cancel_in_this_projection': True,
            'reporter_kinase_state_dependencies': reporter,
            'reporter_relative_weights_symbolic': ['1', 'betaAMP', '1', '0'],
            'reporter_weights_state_order': phosphorylated,
            'weights_apply_to_TSC2': 'unestablished; source weights are AMPKAR-specific',
            'nominal_betaAMP': ampk['unity_modulators']['betaAMP'],
            'source_isoform_heterotrimer_residue_compartment_annotations': 'not supplied by this accepted profile',
            'exact_two_state_kinetic_closure': 'not supplied: phosphorylation/dephosphorylation fluxes retain hidden ligand occupancies'},
        'Sonntag': {'AMPK_states': {k: ss[k] for k in ('AMPK', 'AMPK_pT172')},
            'AMPK_total_initial_source_coordinate': sum(ss[k]['initial_concentration'] for k in ('AMPK', 'AMPK_pT172')),
            'TSC_conversion': {k: laws[k] for k in ('reaction_23', 'reaction_24')},
            'MTOR_and_S6K_forms': {k: ss[k] for k in ('mTORC1', 'mTORC1_pS2448', 'mTORC2', 'mTORC2_pS2481', 'p70S6K', 'p70S6K_pT389')},
            'same_annotation_distinct_site_pool_totals': {'AKT_P31749': [21.4109, 12.2517], 'PRAS40_Q96B36': [13.5613, 17.55]},
            'EIF4E_4EBP1_Raptor_states': [], 'physical_amount_scale': None},
        'SPARCED_reused': {'parent_audit': INPUTS[2], 'forms': forms,
            'S6K_identity_gap': gap['S6K_identity_gap'],
            'relevant_source_reactions': ['vP134','vP136','vP137','vP139','vP140','vP141','vP146','vP147','vP148','vP149','vP150','vP152','vP154','vP156','vTL121','vTL122'],
            'AMPK_state_inventory': 'absent per reused audit; no raw SPARCED scan repeated'},
        'scale_boundary': {'Linden_common_amount_scale': scales['remaining_scale'],
            'new_scalar_normalization_or_rate': None, 'identifier_agreement_is_activity_or_amount_equivalence': False},
        'required_data': ['AMPK alpha/beta/gamma/compartment and activation-site identity with total amount calibration',
            'TSC2-substrate activity of each phosphorylated ligand occupancy; AMPKAR weights cannot substitute',
            'joint TSC2-S1387/T1462/ERK-site occupancy plus free/TSC1-bound split and downstream functional activity',
            'mTORC1/C2/free complex allocation and paired S2448/S2481,4EBP1,S6K/EIF4E observations',
            'RPS6KB1/2-specific totals/site observers and one protein-pool owner',
            'matched cell/input history, time/amount/localization conventions and one upstream/downstream writer per state'],
        'join_status': 'CLOSED; compatible annotation candidates only, no physical/activity state join certified',
        'network_model_rate_or_solver_calls': 0, 'raw_SPARCED_reanalysis': False}
    for name, expected in pins.items(): assert SHA(ROOT/name) == expected
    body = (json.dumps(output, separators=(',', ':'), allow_nan=False)+'\n').encode()
    assert len(body) < 8500
    destination = ROOT/'results/ampk_state_join_readiness_v1.json'
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'wb') as stream: stream.write(body)
    print(json.dumps({'result': str(destination), 'bytes': len(body), 'sha256': SHA(destination)}))


if __name__ == '__main__': main()
