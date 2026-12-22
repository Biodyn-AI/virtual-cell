"""Read the authenticated AMPK AST/JSON; no source import, RHS call or solve."""
from datetime import datetime,timezone
from fractions import Fraction
import ast
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from vhcell.ampk_source_audit import derivative_inventory,weighted_balance


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def changed(left,right):
    return {key:{'left':left.get(key),'right':right.get(key)} for key in sorted(set(left)|set(right)) if left.get(key)!=right.get(key)}


def main():
    acquisitions={
        'results/ampk_rev1_source_acquisition_v1.json':'0e186375c2579d0ec633c7953b4b2381e7dad79d11f66ef4243619f94d29272d',
        'results/ampk_source_comparison_acquisition_v1.json':'5eed03c0eebc9eb4f891f349adff7ab5723a2a176572c7f3021b1370e34c4247'}
    entries=[]
    for name,expected in acquisitions.items():
        assert sha(ROOT/name)==expected
        entries.extend(json.loads((ROOT/name).read_text())['entries'])
    for row in entries:
        raw=Path(row['private_path']).read_bytes()
        assert len(raw)==row['bytes'] and sha(row['private_path'])==row['sha256']
        assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==row['git_blob_sha1']
        assert Path(row['private_path']).stat().st_mode&0o777==0o600
    base=json.loads((ROOT/'results/ampk_rev1_source_acquisition_v1.json').read_text())
    private=Path(base['private_directory']);comparison=private/'source_comparison_v1'
    expected=next(row['sha256'] for row in entries if row['private_path']==str(private/'MM_nonessential_diffrax.py'))
    raw=(private/'MM_nonessential_diffrax.py').read_bytes()
    inventory=derivative_inventory(raw,expected,'MM_nonessential')
    config=json.loads((private/'MM_nonessential.json').read_text());simple=json.loads((private/'metabolism_params.json').read_text())
    complete=json.loads((comparison/'71513c06_metabolism_params_Coccimiglio.json').read_text())
    initial=config['init_conds'];assert inventory['state_order']==list(initial)
    assert all(type(value) in [int,float] and math.isfinite(value) and value>=0 for value in initial.values())
    call=next(node for node in ast.walk(ast.parse(raw)) if isinstance(node,ast.FunctionDef) and node.name=='__call__')
    arguments={node.value.slice.value:node.targets[0].id for node in call.body if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and isinstance(node.value,ast.Subscript) and isinstance(node.value.value,ast.Name) and node.value.value.id=='args'}
    assert [arguments[i]for i in range(len(arguments))]==config['params']
    bound=['AMP_AMPK','ADP_AMPK','ATP_AMPK','AMP_pAMPK','ADP_pAMPK','ATP_pAMPK']
    ampk=['AMPK','pAMPK']+bound
    pools={'free_AXP':{name:1 for name in ['AMP','ADP','ATP']},
           'free_plus_bound_AXP':{name:1 for name in ['AMP','ADP','ATP']+bound},
           'AMPK_total':{name:1 for name in ampk},
           'reporter_total':{'AMPKAR':1,'pAMPKAR':1},
           'CaM_total':{'CaM':1,'CaCaM':1},'CaMKK_total':{'CaMKK':1,'CaMKK_act':1}}
    balances={name:weighted_balance(inventory['derivatives'],weights) for name,weights in pools.items()}
    for name in ['free_plus_bound_AXP','AMPK_total','reporter_total','CaM_total','CaMKK_total']:assert balances[name]=={},name
    assert balances['free_AXP']=={f'J{i}':-1 for i in range(1,7)}
    # Signed source-coordinate phosphoryl inventory. This does not create an
    # artificial chemical species or claim physical units/whole chemistry.
    phosphorus={name:weight for name,weight in [('AMP',1),('ADP',2),('ATP',3),('PCr',1),('AMP_AMPK',1),('ADP_AMPK',2),('ATP_AMPK',3),('AMP_pAMPK',1),('ADP_pAMPK',2),('ATP_pAMPK',3)]}
    energy_balance=weighted_balance(inventory['derivatives'],phosphorus)
    assert energy_balance=={'Jgly':1,'Jhydro':-1,'Joxphos':1}
    covalent=dict(phosphorus)
    for name in ['pAMPK','AMP_pAMPK','ADP_pAMPK','ATP_pAMPK','pAMPKAR','CaMKK_act']:covalent[name]=covalent.get(name,0)+1
    full_phosphoryl_balance=weighted_balance(inventory['derivatives'],covalent)
    assert full_phosphoryl_balance['J18']==1 and full_phosphoryl_balance['J21']==-1 and full_phosphoryl_balance['J7']==1
    fixed=inventory['fixed_parameter_fields'];assert len(fixed)==18
    assert set(fixed)==set(complete['metab_params_basal'])==set(complete['metab_params_stress'])
    missing=sorted(set(fixed)-set(simple['metab_params_basal']));assert len(missing)==8
    assert list(changed(complete['metab_params_basal'],complete['metab_params_stress']))==['kGly']
    assert Fraction(str(complete['metab_params_stress']['kGly']))/Fraction(str(complete['metab_params_basal']['kGly']))==Fraction(1,100)
    assert 0<=initial['PCr']<=complete['metab_params_basal']['TCr']
    main_row=next(row for row in entries if row.get('commit','').startswith('fae0a551') and row['source_path'].endswith('MM_nonessential_diffrax.py'))
    main_raw=Path(main_row['private_path']).read_bytes();main_inventory=derivative_inventory(main_raw,main_row['sha256'],'MM_nonessential')
    main_config=json.loads((comparison/'fae0a551_MM_nonessential.json').read_text())
    assert len(main_inventory['state_order'])==14 and len(inventory['state_order'])==19
    same_derivatives={name:main_inventory['derivatives'][name]==inventory['derivatives'][name]for name in main_inventory['state_order']}
    assert all(same_derivatives.values())
    files={str(Path(__file__).relative_to(ROOT)):sha(__file__),
           'src/vhcell/ampk_source_audit.py':sha(ROOT/'src/vhcell/ampk_source_audit.py'),
           'tests/test_ampk_source_audit.py':sha(ROOT/'tests/test_ampk_source_audit.py'),**acquisitions}
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'passed':True,
      'scope':'Exact AST signed-flux and parameter-source audit only. No acquired source import/compilation/evaluation, package dependency import, native model, RHS call or integration.',
      'input_sha256':{**files,**{row['private_path']:row['sha256']for row in entries}},
      'rev1_state_order':inventory['state_order'],'rev1_flux_count':len(inventory['fluxes']),
      'derivative_integer_coefficients':inventory['derivatives'],'inventory_weights':pools,'inventory_per_flux_residuals':balances,
      'AXP_PCr_phosphoryl_residuals':energy_balance,'AXP_PCr_plus_declared_protein_phosphoryl_residuals':full_phosphoryl_balance,
      'source_coordinate_initial_totals':{name:float(sum(Fraction(str(initial[state]))*weight for state,weight in weights.items()))for name,weights in pools.items()},
      'creatine_relation':{'PCr':initial['PCr'],'TCr':complete['metab_params_basal']['TCr'],'implicit_Cr':float(Fraction(str(complete['metab_params_basal']['TCr']))-Fraction(str(initial['PCr']))),'TCr_minus_PCr_is_algebraic_not_separate_state':True},
      'fixed_metabolism_fields':fixed,'fields_absent_from_simple_parameter_file':missing,
      'full_CK_parameter_file_resolves_all18fields':True,'complete_CK_basal_to_stress_changes':changed(complete['metab_params_basal'],complete['metab_params_stress']),
      'simple_basal_to_stress_changes':changed(simple['metab_params_basal'],simple['metab_params_stress']),
      'rev1_nominal_original_to_nominal_changes':changed(config['nominal_params_original'],config['nominal_params']),
      'main_to_rev1_initial_changes':changed(main_config['init_conds'],initial),
      'main_to_rev1_nominal_changes':changed(main_config['nominal_params'],config['nominal_params']),
      'main_to_rev1_state_change':{'main_count':14,'rev1_count':19,'added_states':[name for name in inventory['state_order']if name not in main_inventory['state_order']],'shared_integer_derivative_rows_unchanged':same_derivatives},
      'source_glycolysis_variants':{'standalone':'2*kGly*ADP*ADP','integrated':'self.kGly*ADP','interchangeable_parameters_claimed':False},
      'units':{'file_declared_concentration_scale':None,'file_declared_time_scale':None,'compartment_volumes_declared':False,'paper_reports_nucleotide_mM':True,'paper_to_file_unit_assignment_verified':False,'deduced_only_if_common_concentration_coordinate':'Integrated kGly has inverse-time units; standalone kGly has inverse-concentration/inverse-time units. Kinase kcat has inverse-time units. Deductions do not assign mM/uM or seconds to source values.'},
      'energy_and_feedback_limits':['AXP adenine-moiety closure needs all six bound nucleotide states; free AXP alone is not invariant.',
       'Glycolysis/OXPHOS/hydrolysis have no explicit glucose/O2/Pi/water/H states. Protein phosphorylation/dephosphorylation has no ATP/ADP debit or Pi credit.',
       'Covalent protein phosphate diagnostic uses annotated phospho/active markers and demonstrates implicit sources/sinks, not full atom/charge chemistry.',
       'Creatine is implicit TCr-PCr; CK transfers phosphate into PCr, despite source Pi-forming comment. No model Pi state exists.',
       'No AMPK-to-mTOR/ULK1/expression/nutrient-uptake or energy-demand feedback appears in these acquired RHS files.',
       'No intrinsic timed stress scheduler: source t is unused; fixed-parameter basal/stress choice and source setter/caller behavior need a separately pinned execution contract.',
       'Source header claims MAPK/double-binding/mass-action but actual class uses single-nucleotide AMPK states and Michaelis-Menten terms; retain actual equations.',
       'Publication2025 to mainApr2025/rev1Mar2026 mapping and nominal/original/prior/fitted parameter selection remain unresolved; no combined or repaired source variant.'],
      'native_execution_ready':False,'acquired_source_function_calls':0,'new_simulations':0,'new_dependencies_installed':0}
    for row in entries:assert sha(row['private_path'])==row['sha256']
    output=ROOT/'results/ampk_rev1_static_source_audit_v1.json';encoded=(json.dumps(report,indent=2,allow_nan=False)+'\n').encode();assert len(encoded)<24576
    with output.open('xb')as stream:stream.write(encoded)
    print(json.dumps({'receipt':str(output.relative_to(ROOT)),'sha256':sha(output),'bytes':len(encoded),'state_count':len(inventory['state_order']),'closed_moieties':list(name for name,value in balances.items()if not value)}))


if __name__=='__main__':main()
