"""Private objective-unit diagnostic; all feasible sets and tolerances unchanged."""
import argparse,decimal,hashlib,importlib.util,json,math,sys,time
from pathlib import Path
import numpy as np,cobra
from cobra.util.array import create_stoichiometric_matrix
sys.path.insert(0,str(Path.cwd()/'src'))
from vhcell.biosynthesis import _solve_with_exact_zero_columns
D=decimal.Decimal;CTX=decimal.Context(prec=80)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def op(a,b,name,rounding):
 with decimal.localcontext(CTX) as ctx:
  ctx.rounding=rounding
  return getattr(ctx,name)(a,b)
def weak_dual_upper(S,B,c,y):
 """Outward-rounded weak-dual bound for ANY finite equality multiplier y.

 For Sv=0, c.v=(c-S.Ty).v. Maximize each residual coefficient over
 its finite interval l<=v<=u. No assumption of dual optimality is needed.
 """
 C=S.tocsc();total=D(0)
 assert np.all(np.isfinite(B)) and np.all(np.isfinite(y))
 for j in range(C.shape[1]):
  lo=hi=D.from_float(float(c[j]))
  for position in range(C.indptr[j],C.indptr[j+1]):
   a=D.from_float(float(C.data[position]));b=D.from_float(float(y[C.indices[position]]))
   pl=op(a,b,'multiply',decimal.ROUND_FLOOR);ph=op(a,b,'multiply',decimal.ROUND_CEILING)
   lo=op(lo,ph,'subtract',decimal.ROUND_FLOOR);hi=op(hi,pl,'subtract',decimal.ROUND_CEILING)
  ends=[op(r,D.from_float(float(bound)),'multiply',decimal.ROUND_CEILING) for r in [lo,hi]for bound in B[j]]
  total=op(total,max(ends),'add',decimal.ROUND_CEILING)
 return total
from scipy.sparse import csr_matrix
assert weak_dual_upper(csr_matrix([[1.,-2]]),np.array([[0,1],[0,1000.]]),[0,1],[-.5])==D('.5')
assert weak_dual_upper(csr_matrix([[1.,-2]]),np.array([[0,1],[0,1000.]]),[0,1],[0])==D(1000)
assert weak_dual_upper(csr_matrix([[1.,1]]),np.array([[-1,0],[0,1000.]]),[0,1],[1])==D(1)

def build_operator(model,audits):
 for a in audits:
  for change in a['disabled_background']:model.reactions.get_by_id(change['reaction']).bounds=tuple(change['new_bounds'])
  token=a.get('chain_metabolite',a.get('polymer_metabolite'));model.add_metabolites([cobra.Metabolite(token,formula=a['formal_formula'],charge=a['formal_charge'],compartment=a.get('compartment','c'))])
  coefficients=a.get('translation_stoichiometry',a.get('polymerization_stoichiometry'))
  birth=cobra.Reaction(a['translation_reaction'],lower_bound=0,upper_bound=1000);birth.add_metabolites({model.metabolites.get_by_id(k):v for k,v in coefficients.items()})
  delivery=cobra.Reaction(a['delivery_reaction'],lower_bound=0,upper_bound=1000);delivery.add_metabolites({model.metabolites.get_by_id(token):-1});model.add_reactions([birth,delivery])
 return model

def config_snapshot(model):
 cfg=model.solver.configuration;simplex=getattr(cfg,'_smcp',None)
 return {'feasibility_tolerance':float(cfg.tolerances.feasibility),'simplex':{k:getattr(simplex,k,None)for k in ['tol_bnd','tol_dj','tol_piv','presolve','tm_lim']}}

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--recipe',type=Path,required=True);parser.add_argument('--recipe-sha',required=True);a=parser.parse_args()
 assert sha(a.recipe)==a.recipe_sha
 recipe=json.loads(a.recipe.read_text());assert sha(Path(__file__))==recipe['diagnostic_script_sha256']
 for p,h in recipe['input_sha256'].items():assert sha(p)==h
 root=Path.cwd();footprint=sum(p.stat().st_size for p in root.rglob('*')if p.is_file());import shutil
 if footprint+recipe['output_budget_bytes']>=1024**3 or shutil.disk_usage(root).free-recipe['output_budget_bytes']<=1024**3:raise RuntimeError('Project/free-disk guard failed')
 output=Path(recipe['output_directory']);output.mkdir(parents=True,exist_ok=False);start=time.monotonic()
 summary=json.loads(Path(recipe['profile_summary']).read_text())
 spec=importlib.util.spec_from_file_location('native_source_loader','scripts/run_pten_coupling.py');loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader);models,_=loader.load_models()
 records=[];old_optimize=cobra.Model.optimize;calls=[]
 def observed_optimize(model,*args,**kwargs):
  before=config_snapshot(model);solution=old_optimize(model,*args,**kwargs);calls.append({'before':before,'after':config_snapshot(model),'status':solution.status});return solution
 cobra.Model.optimize=observed_optimize
 try:
  for context in recipe['contexts']:
   audits=[x['audit']for x in summary['metabolism'][context]['tasks']];parent=build_operator(models[context],audits)
   ids=[r.id for r in parent.reactions];index={rid:i for i,rid in enumerate(ids)};metids=[m.id for m in parent.metabolites]
   S=create_stoichiometric_matrix(parent,array_type='lil').tocsr();original_bounds=np.array([r.bounds for r in parent.reactions]);eventcols=[index[a[k]]for a in audits for k in ['translation_reaction','delivery_reaction']]
   zero=np.load(Path(recipe['profile_run'])/(context+'_endpoint_0.npz'))['zero'];assert np.all(zero[eventcols]==0)
   assert np.max(abs(S@zero))<=1e-9 and max(0,np.max(original_bounds[:,0]-zero),np.max(zero-original_bounds[:,1]))<=1e-9
   for task_index in recipe['RNA_task_indices']:
    audit=audits[task_index];L=audit['bases'];active=index[audit['translation_reaction']];port=index[audit['delivery_reaction']]
    for variant in recipe['objective_variants']:
     multiplier={'unit_transcripts':1.,'incorporated_bases':float(L),'hundred_times_bases':float(100*L)}[variant]
     # Each solve starts from a copy of this unoptimized common parent. Only
     # objective units differ; every other task/drain is fixed to zero equally.
     problem=parent.copy();problem.solver='glpk';problem.solver.configuration.timeout=60;problem.solver.configuration.tolerances.feasibility=1e-9
     for j,other in enumerate(audits):
      if j!=task_index:
       for key in ['translation_reaction','delivery_reaction']:problem.reactions.get_by_id(other[key]).bounds=(0,0)
     B=np.array([r.bounds for r in problem.reactions]);problem.objective={problem.reactions.get_by_id(audit['translation_reaction']):multiplier};problem.objective_direction='max'
     assert set(problem.solver.constraints.keys())==set(metids)
     assert all(c.lb==c.ub==0 for c in problem.solver.constraints.values())
     case_start=time.monotonic();solution,eliminated=_solve_with_exact_zero_columns(problem);record={'context':context,'reference':audit['reference'],'RNA_bases':L,'objective_variant':variant,'objective_multiplier':multiplier,'status':solution.status,'solver_configuration_used':calls[-1],'wall_seconds':time.monotonic()-case_start,'eliminated_fixed_zero_column_count':len(eliminated)}
     if solution.status=='optimal':
      v=solution.fluxes.loc[ids].to_numpy(dtype=float);q=float(v[active]);residual=np.asarray(S@v).ravel();row_scale=np.maximum(1.,np.asarray(abs(S)@abs(v)).ravel())
      quality={'absolute_Sv':float(np.max(abs(residual))),'row_scaled_Sv':float(np.max(abs(residual)/row_scale)),'bound_violation':float(max(0,np.max(B[:,0]-v),np.max(v-B[:,1])))}
      others=[col for col in eventcols if col not in [active,port]]
      passed=all(np.isfinite(x) and x<=1e-9 for x in quality.values()) and np.all(np.isfinite(v)) and np.all(v[others]==0) and abs(v[port]-q)<=1e-10*abs(q) and q>=0 and np.isfinite(solution.objective_value) and abs(solution.objective_value/multiplier-q)<=1e-10*max(abs(q),1e-15)
      record.update({'achieved_feasible_transcript_rate':q,'raw_objective_value':float(solution.objective_value),'objective_divided_by_multiplier':float(solution.objective_value/multiplier),'quality':quality,'other_four_events_literal_zero':bool(np.all(v[others]==0)),'passed_unchanged_primal_event_guards':bool(passed),'positive_rate_resolution':'resolved_positive_above_source_floor' if q>1e-7 else ('zero_achieved_point' if q==0 else 'positive_below_source_resolution_floor')})
      if not passed:raise RuntimeError('A scaled endpoint failed unchanged primal/event guards')
      shadow=solution.shadow_prices.reindex(metids).to_numpy(dtype=float)
      if np.all(np.isfinite(shadow)):
       y=shadow/multiplier;c=np.zeros(len(ids));c[active]=1
       r=c-np.asarray(S.T@y).ravel();atlower=abs(v-B[:,0])<=1e-8;atupper=abs(v-B[:,1])<=1e-8;fixed=B[:,0]==B[:,1]
       violations=np.where(atlower,np.maximum(r,0),np.where(atupper,np.maximum(-r,0),abs(r)));violations[fixed]=0
       weak=weak_dual_upper(S,B,c,y)
       record.update({'physical_unit_weak_dual_upper_decimal':str(weak),'weak_dual_upper_minus_achieved_rate':float(weak-decimal.Decimal.from_float(q)),'maximum_physical_directional_reduced_gradient_violation':float(np.max(violations)),
        'weak_dual_scope':'Outward-rounded upper bound for the ideal linear program with these finite binary-input S/bounds and any chosen normalized equality multipliers. The primal endpoint is separately only numerical-feasible within unchanged guards; no exact global optimum is asserted.'})
      else:record['dual_note']='Unavailable/nonfinite equality multipliers; no dual bound asserted.'
      file=output/(context+'_'+str(task_index)+'_'+variant+'.npz');np.savez_compressed(file,ids=np.array(ids),flux=v,metabolites=np.array(metids),shadow_prices=shadow);record['artifact']={'path':str(file),'bytes':file.stat().st_size,'sha256':sha(file)}
     records.append(record);print(json.dumps({k:record[k]for k in ['context','reference','objective_variant','status','achieved_feasible_transcript_rate','weak_dual_upper_minus_achieved_rate']if k in record}),flush=True)
 finally:cobra.Model.optimize=old_optimize
 for p,h in recipe['input_sha256'].items():assert sha(p)==h
 if sum(p.stat().st_size for p in output.rglob('*')if p.is_file())>recipe['output_budget_bytes']:raise RuntimeError('Output budget exceeded')
 report={'recipe_sha256':a.recipe_sha,'diagnostic_script_sha256':sha(Path(__file__)),'records':records,'solver_calls':len(calls),'source_inputs_unchanged':True,'accepted_outputs_or_bounds_modified':False,'wall_seconds':time.monotonic()-start,
  'scope':'Objective-positive-scaling numerical diagnostic on private copies of one unchanged pure feasible set per RNA/context. Feasible rates and weak dual bounds are separate; a solver optimal status is not by itself a global-max certificate.',
  'numerical_rules':'Same feasibility1e-9, inherited dual settings, literal zero other events, same primal/bound1e-9 and own event relative1e-10 guards. No tolerance relaxation or biological parameter change.',
  'passed_unchanged_endpoint_guards':all(r.get('passed_unchanged_primal_event_guards',False)for r in records)}
 p=Path(recipe['report_path']);p.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({'done':True,'solver_calls':len(calls),'report':str(p),'wall_seconds':report['wall_seconds']},indent=2))
if __name__=='__main__':main()
