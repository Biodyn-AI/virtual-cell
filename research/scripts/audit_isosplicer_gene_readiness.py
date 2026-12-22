"""Prepare static SRSF6 source-default facts/proposal; no model construction."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

from vhcell.isosplicer_readiness import arithmetic,default_parameters,template_budget

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'artifacts/isosplicer_source_v1/model'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def count_calls(node,name):
    return sum(isinstance(item,ast.Call) and isinstance(item.func,ast.Attribute) and item.func.attr==name for item in ast.walk(node))


def main(output,proposal):
    metadata=json.loads((ROOT/'results/isosplicer_source_acquisition_v1.json').read_text())
    manifest={row['relative_source_path']:row for row in metadata['members']}
    texts={};trees={};hashes={}
    for name in ['isosplicer.py','hook.py','runGene.py']:
        path=SOURCE/name;expected=manifest['model/'+name]['sha256']
        if sha(path)!=expected:raise ValueError('Pinned source changed: '+name)
        hashes[str(path.relative_to(ROOT))]=expected;texts[name]=path.read_text();trees[name]=ast.parse(texts[name])
    main_functions={node.name:node for node in trees['isosplicer.py'].body if isinstance(node,ast.FunctionDef)}
    defaults=default_parameters(texts['isosplicer.py'].encode(),hashes[str((SOURCE/'isosplicer.py').relative_to(ROOT))])
    params=defaults['parameters'];fn=main_functions['setSimVars']
    post={ast.unparse(node.targets[0]):node.value for node in fn.body if isinstance(node,ast.Assign)}
    volume=post["simVars['Values']['V']"]
    if not isinstance(volume,ast.BinOp) or not isinstance(volume.op,ast.Mult) or ast.dump(volume.left)!=ast.dump(ast.parse("simVars['Values']['V']",mode='eval').body):
        raise ValueError('Exact source fL-to-L conversion required')
    conversion=arithmetic(volume.right,{})
    avogadro=arithmetic(post["simVars.loc['AN']"],{})[0]
    instantaneous=arithmetic(post["simVars.loc['instantaneous']"],{})[0]
    topology=json.loads((ROOT/'runs/isosplicer_xlsx_v1/summary.json').read_text())['topology']
    budget=template_budget(topology,elongation=params['trsc_elongation'],extra_time=60)
    # Verify the source template dimensions before reporting their expansion.
    uniform=main_functions['splicingRxnsUniform']
    calls={name:count_calls(main_functions[name],'addReaction') for name in ['initSim','trscRxns','splicingRxnsUniform']}
    if calls!={'initSim':2,'trscRxns':2,'splicingRxnsUniform':12}:raise ValueError('Source reaction template structure changed')
    hook=next(node for node in trees['hook.py'].body if isinstance(node,ast.ClassDef) and node.name=='SplicingSolver')
    methods={node.name:node for node in hook.body if isinstance(node,ast.FunctionDef)}
    normal_return=methods['hookSimulation'].body[-1]
    if not isinstance(normal_return,ast.Return) or not isinstance(normal_return.value,ast.Constant) or normal_return.value.value!=1:
        raise ValueError('Normal hook must retain native propensity-refresh return1')
    writes=[]
    for method in methods.values():
        for node in ast.walk(method):
            if not isinstance(node,(ast.Assign,ast.AugAssign)):continue
            targets=node.targets if isinstance(node,ast.Assign) else [node.target]
            if any(isinstance(target,ast.Subscript) and isinstance(target.value,ast.Attribute) and isinstance(target.value.value,ast.Name) and target.value.value.id=='self' and target.value.attr=='counts' for target in targets):
                writes.append({'method':method.name,'line':node.lineno,'expression':ast.unparse(node)})
    if len(writes)!=7:raise ValueError('Exact seven source live-count mutation sites required')
    factors={name:int(params['total_'+name]*params['free_'+name]) for name in ['u1','u2','tri']}
    nuclear_liters=params['V']*conversion
    rates={'u1_count_bimolecular':params['u1f']/avogadro/nuclear_liters,
           'u2_count_bimolecular':params['u2f']/avogadro/nuclear_liters,
           'tri_count_bimolecular':params['triuf']/avogadro/nuclear_liters}
    selected=['setSimVars','initSim','getGeneData','getIsoforms','getSpliceSiteIdx','getAllowedSplicePairs',
              'trscRxns','splicingRxnsUniform','index_to_letter']
    selected_AST={name:{'line':main_functions[name].lineno,'end_line':main_functions[name].end_lineno,
        'AST_sha256':hashlib.sha256(ast.dump(main_functions[name],include_attributes=False).encode()).hexdigest()} for name in selected}
    comments=[{'line':i,'text':line.strip()} for i,line in enumerate(texts['isosplicer.py'].splitlines(),1)
              if fn.lineno<=i<=fn.end_lineno and any(word in line for word in ['Measurement','yeast','Arbitrary','Elongation rate','HeLa','Hela'])]
    dependencies=['scripts/audit_isosplicer_gene_readiness.py','src/vhcell/isosplicer_readiness.py','tests/test_isosplicer_readiness.py',
        'results/isosplicer_source_acquisition_v1.json','runs/isosplicer_xlsx_v1/summary.json','results/isosplicer_xlsx_saved_independent_review_v1.json']
    inputs={**hashes,**{name:sha(ROOT/name) for name in dependencies}}
    facts={'schema':'vhcell.isosplicer_static_gene_readiness.v1','passed':True,'input_sha256':inputs,
        'source_default_arithmetic':defaults,'nuclear_volume_L':nuclear_liters,'Avogadro_source':avogadro,
        'instantaneous_source_value':instantaneous,'initial_free_factor_counts':factors,
        'whole_cell_to_integer_nuclear_volume_ratio':defaults['environment']['cellV']/params['V'],
        'source_count_bimolecular_coefficients':rates,'source_template_call_sites':calls,'static_template_budget':budget,
        'selected_function_AST':selected_AST,'source_parameter_comments':comments,'hook_count_mutations':sorted(writes,key=lambda item:item['line']),
        'normal_hook_refresh_return':1,'source_model_functions_executed':0,'gene_model_constructed':False,
        'native_engine_HDF5_or_SSA_calls':0,
        'restrictions':['Source-default reference only; whole-cell-derived factors are put into an integer nuclear-fL reference, without matched cell physiology or MCF10A calibration.',
          'triuf is explicitly inferred from yeast; trsc_init explicitly arbitrary. Comments are source provenance claims, not independently validated measurements.',
          'Normal hook returns1 after mutations; exceptions may bypass it and must reject a run. self.counts retains a borrowed native view; never access it outside a live callback.',
          'Only one fresh solver/genes object and one replicate. First observed hook must be<1.9 for source restart initialization; do not assume a callback exactly at t=1.',
          'At transcription completion free factors are overwritten to totals while bound complexes may remain/release. This is an external reset, not conserved machinery or energy replenishment.',
          'TrscAct is consumed once; restoration is commented. Completion leaves lastTrscPos stale. No supported continuous multi-RNA recycling claim.',
          'Use exact annotation getIsoforms. Dormant mapIsoforms passes list top into string find/split recursion and does not enforce annotation allowed-pair provenance; do not repair/activate it.',
          'Never execute runGene.py: top-level parsing, unquoted rm-rf, uncontrolled output/GPU assignment and no seed. Use a separately approved fresh CPU launcher.',
          'Set PYTHONHASHSEED before interpreter startup and record raw species/reaction order. Do not sort source construction or confuse Python hash seed with native RNG seed.',
          'The instantaneous deletion coefficient is passed to two-reactant source rules without volume conversion; do not promote its s^-1 comment to independently checked dimensional chemistry or assign ATP costs.']}
    cap=5_000_000
    plan={'status':'DRAFT_NOT_EXECUTABLE','action':'proposed_source_default_single_gene_reference','native_model_construction_authorized':False,
        'SSA_authorized':False,'source_input_sha256':inputs,'source_gene':'SRSF6','kinetics':'global/uniform',
        'varsFile':None,'mID':1,'pb':0,'coTrsc':True,'replicates':1,
        'software_seed_proposal':20261117,'PYTHONHASHSEED_proposal':'0 before interpreter startup',
        'source_hook_interval':1.0,'source_write_interval':1.0,'source_horizon':budget['CLI_horizon_source_time'],
        'maxSteps_proposal':cap,'expected_graph_dimensions':{'species':budget['expected_species'],'reactions':budget['expected_reactions']},
        'conditional_all_species_count_bound':{'value':max(factors.values())+3*cap,'basis':'mID1, native per-state positive increment<=1/event, at most2 source mRNA increments/hook, hooks<=events, reset targets<=largest initial pool. Must verify exact constructed graph/observer before treating this as a certificate.','below_HDF5_signed_int32':max(factors.values())+3*cap<2**31},
        'required_open_gates':['Accepted genuine pyLM.CME/h5py compatibility and SpeciesNames ownership gate.',
          'Independent static source/default/reset/clock review and root-approved construction protocol.',
          'Exact unmodified source construction:75species/82reactions, parameters/order/stoichiometry audited before simulation.',
          'Bounded new runtime protocol with callback-exception rejection, view-lifetime discipline, first-hook<1.9 and evidence of complete horizon rather than step-cap truncation.',
          'Numerical reference only; no isoform-frequency prediction/experimental validation, resource coupling, parameter fit or cross-context transfer.'],
        'source_functions_to_call_only_after_approval':selected,'historical_native_cli_to_execute':False}
    phase=json.loads((ROOT/'results/resource_budget_phase_v4.json').read_text())
    if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())+phase['reserved_future_output_bytes']+65536>=1024**3 or shutil.disk_usage(ROOT).free<1024**3:
        raise ValueError('Static metadata resource floor')
    for path,body in [(output,facts),(proposal,plan)]:
        encoded=(json.dumps(body,indent=2,allow_nan=False)+'\n').encode()
        if len(encoded)>32768:raise ValueError('Static metadata output cap')
        with Path(path).open('xb') as stream:stream.write(encoded)
    print(json.dumps({'facts_sha256':sha(output),'proposal_sha256':sha(proposal),'defaults':params,'factors':factors,'budget':budget,'native_calls':0}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);parser.add_argument('--proposal',required=True);a=parser.parse_args();main(a.output,a.proposal)
