"""Independent saved-vector replay and exact-rational weak-dual verification."""
from pathlib import Path
from fractions import Fraction
from decimal import Decimal
import hashlib,importlib.util,json,time
import cobra,numpy as np
from cobra.util.array import create_stoichiometric_matrix

root=Path.cwd(); started=time.monotonic()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
recipe_path=Path('models/pten_rna_objective_scaling_protocol_v1.json')
assert sha(recipe_path)=='bf69483e58bb123cbba26827ae6b5cebcf8501f48ae3a53965cd278bc4d7d925'
recipe=json.loads(recipe_path.read_text())
assert all(sha(p)==h for p,h in recipe['input_sha256'].items())
run=Path(recipe['output_directory']); report=json.loads((run/'summary.json').read_text())
assert sha(run/'summary.json')=='173302be87694df9cd906901703ea7952fdae291f83e937d08d76a4e5ed7fd9c'
assert report['passed_registered_regression'] and len(report['records'])==6 and len(report['solver_calls'])==12
prior=json.loads(Path(recipe['profile_summary']).read_text())
diagnostic=json.loads(Path(recipe['private_diagnostic']).read_text())
spec=importlib.util.spec_from_file_location('source_loader','scripts/run_pten_coupling.py')
loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)
def prohibited(*args,**kwargs):raise AssertionError('Read-only replay cannot call an optimizer')
cobra.Model.optimize=prohibited
models,_=loader.load_models();checks=[]
for name,model in models.items():
 audits=[item['audit']for item in prior['metabolism'][name]['tasks']]
 # Construct from independently retained coefficients, not public task builders.
 for audit in audits:
  for change in audit['disabled_background']:model.reactions.get_by_id(change['reaction']).bounds=tuple(change['new_bounds'])
  token=audit.get('chain_metabolite',audit.get('polymer_metabolite'))
  model.add_metabolites([cobra.Metabolite(token,formula=audit['formal_formula'],charge=audit['formal_charge'],compartment=audit.get('compartment','c'))])
  coefficients=audit.get('translation_stoichiometry',audit.get('polymerization_stoichiometry'))
  task=cobra.Reaction(audit['translation_reaction'],lower_bound=0,upper_bound=1000)
  task.add_metabolites({model.metabolites.get_by_id(k):v for k,v in coefficients.items()})
  drain=cobra.Reaction(audit['delivery_reaction'],lower_bound=0,upper_bound=1000)
  drain.add_metabolites({model.metabolites.get_by_id(token):-1});model.add_reactions([task,drain])
 ids=[r.id for r in model.reactions];index={key:i for i,key in enumerate(ids)}
 metabolites=[m.id for m in model.metabolites]
 S=create_stoichiometric_matrix(model,array_type='lil').tocsc()
 base_bounds=np.asarray([r.bounds for r in model.reactions]);controls=[index[a[key]]for a in audits for key in ['translation_reaction','delivery_reaction']]
 for task_index in [2,3,4]:
  audit=audits[task_index];active,port=[index[audit[key]]for key in ['translation_reaction','delivery_reaction']]
  record=next(r for r in report['records']if r['context']==name and r['reference']==audit['reference'])
  assert sha(record['artifact']['path'])==record['artifact']['sha256']
  with np.load(record['artifact']['path'])as archive:
   assert archive['ids'].tolist()==ids
   zero,peak=archive['zero'],archive['peak']
  B=base_bounds.copy()
  for i,a in enumerate(audits):
   if i!=task_index:
    for key in ['translation_reaction','delivery_reaction']:B[index[a[key]]]=0
  primal=[]
  for values in [zero,peak]:
   assert np.all(np.isfinite(values))
   residual=np.asarray(S@values).ravel();scale=np.maximum(1.,np.asarray(abs(S)@abs(values)).ravel())
   quality={'absolute_Sv':float(np.max(abs(residual))),'row_scaled_Sv':float(np.max(abs(residual)/scale)),
    'bound_violation':float(max(0,np.max(B[:,0]-values),np.max(values-B[:,1])))}
   assert max(quality.values())<=1e-9;primal.append(quality)
  assert np.all(zero[controls]==0)
  assert np.all(peak[[j for j in controls if j not in [active,port]]]==0)
  q=float(peak[active]);assert q==record['checks']['achieved_physical_transcript_rate'] and abs(peak[port]-q)<=1e-10*q
  previous=next(r for r in diagnostic['records']if r['context']==name and r['reference']==audit['reference']and r['objective_variant']=='incorporated_bases')
  dual_path=Path(previous['artifact']['path']);assert sha(dual_path)==previous['artifact']['sha256']
  with np.load(dual_path)as archive:
   assert archive['ids'].tolist()==ids and set(archive['metabolites'].tolist())==set(metabolites)
   duals=dict(zip(archive['metabolites'].tolist(),archive['shadow_prices']))
  # The normalization is itself the exact binary64 price input to the old proof.
  prices=[Fraction.from_float(float(duals[key]/audit['bases']))for key in metabolites]
  exact_upper=Fraction(0)
  for column in range(S.shape[1]):
   residual=Fraction(int(column==active))
   for position in range(S.indptr[column],S.indptr[column+1]):
    residual-=Fraction.from_float(float(S.data[position]))*prices[S.indices[position]]
   exact_upper+=max(residual*Fraction.from_float(float(bound))for bound in B[column])
  production_upper=record['endpoint_metadata']['weak_dual_upper_bound']['physical_rate_decimal']
  assert Fraction(Decimal(production_upper))>=exact_upper
  assert Fraction(Decimal(previous['physical_unit_weak_dual_upper_decimal']))>=exact_upper
  checks.append({'context':name,'reference':audit['reference'],'source_NPZ_sha256':record['artifact']['sha256'],
   'primal_zero_and_peak':primal,'literal_zero_controls_pass':True,'physical_rate':q,
   'independent_retained_dual_sha256':previous['artifact']['sha256'],
   'exact_rational_weak_upper_numerator':str(exact_upper.numerator),'exact_rational_weak_upper_denominator':str(exact_upper.denominator),
   'production_decimal_upper_encloses_exact_retained_dual_bound':True,
   'production_upper_equals_private_diagnostic_upper_decimal':Decimal(production_upper)==Decimal(previous['physical_unit_weak_dual_upper_decimal'])})
assert all(sha(p)==h for p,h in recipe['input_sha256'].items())
receipt={'reviewer':'Independent /root/metabolism_baseline','script_sha256':sha(__file__),
 'recipe_sha256':sha(recipe_path),'summary_sha256':sha(run/'summary.json'),'checks':checks,
 'optimizer_calls':0,'all6saved_endpoints_and_independent_upper_witnesses_pass':True,
 'scope':'Native operators rebuilt directly from retained exact coefficients. Reported decimal upper bounds independently enclose exact-rational residual bounds from separately sealed L-scaled shadow witnesses on the identical pure feasible sets. Primal vectors remain numerical-feasible, not exact feasible/global-optimum proofs. No biology, bounds, source or prior output changes.',
 'wall_seconds':time.monotonic()-started}
p=Path('results/pten_production_rna_scaling_saved_replay_v1.json');p.open('x').write(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({'passed':True,'receipt':str(p),'sha256':sha(p),'wall_seconds':receipt['wall_seconds'],'optimizer_calls':0}))
