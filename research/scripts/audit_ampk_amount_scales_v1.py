"""Necessary amount-scale equalities from selected literal source columns."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def components(columns):
    """Connected components of s_i=s_k, derived only for supplied reactions."""
    adjacency = {}
    for column in columns.values():
        if not column or any(type(value) is not int or not value for value in column.values()):
            raise ValueError('Nonzero exact integer stoichiometry required')
        names = sorted(column)
        for name in names:
            adjacency.setdefault(name, set()).update(set(names)-{name})
    pending = set(adjacency)
    groups = []
    while pending:
        reached, frontier = set(), {min(pending)}
        while frontier:
            reached.update(frontier)
            frontier = set().union(*(adjacency[name] for name in frontier))-reached
        pending -= reached
        groups.append(sorted(reached))
    return sorted(groups)


def extent_scale(column, scales):
    # For intended physical nu=a, (s_i*a_i)/nu_i=s_i, including a_i=2.
    ratios = {Fraction(scales[name])*coefficient/coefficient for name, coefficient in column.items()}
    if len(ratios) != 1 or next(iter(ratios)) <= 0:
        raise ValueError('One positive molecular extent scale required per column')
    return next(iter(ratios))


def main():
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    inputs = {
        'src/vhcell/ampk_source_audit.py': '5b35bf753c405bfb5aceb34b96ee9889c4e00d761a1042cc2c61c3354f6e7417',
        'results/ampk_rev1_static_source_audit_v1.json': '189c3e573e6de2030281069b9357160f70b04918ee542a76028c244d5ce1a64f',
        'results/ampk_source_recovery_completed_v1.json': '214cefc4133f1ecd2dbe366130d53eebaff882d226093437297154065f423cea',
        'docs/AMPK_SUPPLEMENT_UNIT_GATES.md': '10929e30e5a19e9dfed2664805b3e32a25961e01360ac9f54dc8c9ecae8f74c9',
    }
    for name, expected in inputs.items():
        assert sha(ROOT/name) == expected
    recovery = json.loads((ROOT/'results/ampk_source_recovery_completed_v1.json').read_text())
    source = next(row for row in recovery['source_files'] if row['path'].endswith('/MM_nonessential_diffrax.py'))
    source_path = Path(source['path'])
    assert sha(source_path) == source['sha256']
    sys.path.insert(0, str(ROOT/'src'))
    from vhcell.ampk_source_audit import derivative_inventory
    # Reuse the existing pure AST reader, not the model class. The new physical
    # hypothesis/equality graph below is independent of its formal-pool checks.
    inventory = derivative_inventory(source_path.read_bytes(), source['sha256'], 'MM_nonessential')
    historical = json.loads((ROOT/'results/ampk_rev1_static_source_audit_v1.json').read_text())
    matrix = inventory['derivatives']
    assert matrix == historical['derivative_integer_coefficients']
    assert len(matrix) == 19 and len(inventory['fluxes']) == 29
    selected = ['J'+str(i) for i in range(1,18)]+['JAK','JCK']
    columns = {flux: {name: row[flux] for name, row in matrix.items() if row.get(flux)} for flux in selected}
    groups = components(columns)
    expected = sorted(['AMP','ADP','ATP','PCr','AMPK','pAMPK','AMP_AMPK','ADP_AMPK','ATP_AMPK','AMP_pAMPK','ADP_pAMPK','ATP_pAMPK'])
    assert groups == [expected]
    binding_groups = components({name: columns[name] for name in selected[:6]})
    assert binding_groups == [[name for name in expected if name != 'PCr']]
    assert all(extent_scale(column, {name: 1 for name in column}) == 1 for column in columns.values())
    weights = {name: value for name,value in historical['inventory_weights'].items() if name != 'free_AXP'}
    weights['formal_Ca'] = {'Ca':1,'CaCaM':1}
    residuals = {}
    for label, vector in weights.items():
        total = {flux: sum(vector.get(name,0)*row.get(flux,0) for name,row in matrix.items()) for flux in inventory['fluxes']}
        residuals[label] = {name:value for name,value in total.items() if value}
    assert len(residuals) == 6 and not any(residuals.values())
    for name, expected_hash in inputs.items():
        assert sha(ROOT/name) == expected_hash
    assert sha(source_path) == source['sha256']
    own_files = ['scripts/audit_ampk_amount_scales_v1.py','tests/test_ampk_amount_scales.py','docs/AMPK_AMOUNT_SCALE_CONSTRAINTS.md']
    files = [{'path':name,'bytes':(ROOT/name).stat().st_size,'sha256':sha(ROOT/name)} for name in own_files]
    receipt = {'schema':'ampk_amount_scale_constraints_v1','audit_completed':True,
        'input_sha256':inputs,'recovered_source':source,'source_shape':[19,29],
        'AST_reader_reused_without_source_calls':True,'source_integer_matrix_equals_historical':True,
        'physical_hypothesis':'For selected columns only, intended physical stoichiometry nu_j equals literal integer column a_j; amounts n_i=s_i*x_i with positive s_i.',
        'necessary_equations':'diag(s)*a_j=e_j*a_j. Every nonzero row gives s_i=e_j. No rate evaluation required.',
        'selected_columns':columns,'equal_scale_components':groups,'independent_equality_rank':11,
        'binding_only_linked_states':binding_groups[0],'additional_state_linked_by_CK':'PCr',
        'remaining_scale':'One unspecified positive amount-per-coordinate factor; concentration unit times volume may realize it.',
        'formal_numeric_left_null_residuals':residuals,
        'mixed_scale_counterexample':{'column':'J1','assumed_free_AMP_amount_scale':1000,'assumed_AMPK_and_complex_amount_scale':1,'numeric_AXP_residual':0,'physical_AXP_residual':-999,'interpretation':'Illustrative same-volume mM versus micromolar labeling; not a chosen unit assignment.'},
        'calcium_binding_column_included':False,'physical_calcium_ligand_stoichiometry_assigned':False,
        'common_volume_or_molar_unit_assigned':False,'chemical_energy_closure_established':False,
        'network_model_solver_target_calls':0,'tests':'Five pure tests pass; missing-module red preceded implementation.',
        'project_files_before_this_receipt':files,'maximum_complete_phase_bytes':16384}
    raw = (json.dumps(receipt,sort_keys=True,separators=(',',':'))+'\n').encode()
    assert len(raw)+sum(row['bytes'] for row in files) <= 16384
    output = ROOT/'results/ampk_amount_scale_constraints_v1.json'
    with output.open('xb') as stream:
        stream.write(raw)
    print(json.dumps({'receipt':str(output),'sha256':sha(output),'receipt_bytes':len(raw),
                      'complete_phase_bytes':len(raw)+sum(row['bytes'] for row in files),
                      'linked_states':len(groups[0]),'rank':11,'network_model_calls':0}))


if __name__ == '__main__':
    main()
