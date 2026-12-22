"""Prepare metadata from accepted files; never execute a gene/source class."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
HOOK_SHA='0cad2a15dc0642e98f60cea5b68c14f469306adb09427478ecf420d244485eb4'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import numpy as np
    result_path=ROOT/'results/isosplicer_native_construction_v1.json'
    review_path=ROOT/'results/isosplicer_native_construction_saved_independent_review_v1.json'
    result=json.loads(result_path.read_text());review=json.loads(review_path.read_text())
    if (not result['passed'] or result['SSA_calls']!=0 or not review['passed']
            or review['summary_SHA256']!=sha(result_path) or review['SSA_calls_in_original_and_review']!=0):
        raise ValueError('Accepted separate no-SSA construction and independent saved review required')
    private=Path(result['private_prefix']);operator=private/'native_operator.npz'
    record=result['private_artifacts'][str(operator)]
    if sha(operator)!=record['sha256'] or operator.stat().st_size!=record['bytes']:
        raise ValueError('Exact accepted native operator required')
    graph=json.loads((private/'python_graph.json').read_text())
    core=ROOT/'src/vhcell/isosplicer_hook_observer.py'
    definition=importlib.util.spec_from_file_location('pure_hook_preparation',core)
    helper=importlib.util.module_from_spec(definition);definition.loader.exec_module(helper)
    source=ROOT/'artifacts/isosplicer_source_v1/model/hook.py'
    node=helper.source_solver_definition(source.read_bytes(),HOOK_SHA)
    params=graph['parameters_actual']
    if params['pb']!=0. or params['trsc_elongation']!=2000.:raise ValueError('Exact default uniform source context required')
    resets={key[6:]:int(value) for key,value in params.items()
            if key.startswith('total_') and 'free_'+key[6:] in params}
    with np.load(operator,allow_pickle=False) as arrays:
        certificate=helper.count_envelope(graph['species'],arrays['initial'].tolist(),
            arrays['S'].tolist(),arrays['D'].tolist(),arrays['types'].tolist(),
            arrays['rates'][:,0].tolist(),resets,232,5000000)
    files=[core,ROOT/'tests/test_isosplicer_hook_observer.py',Path(__file__),
        ROOT/'docs/ISOSPLICER_NATIVE_HOOK_GATE.md',result_path,review_path,source,operator,
        private/'python_graph.json',ROOT/'models/isosplicer_native_construction_protocol_v1.json',
        ROOT/'results/isosplicer_native_construction_raw_preservation_v1.json',
        ROOT/'scripts/reproduce_isosplicer_native_construction.py',ROOT/'src/vhcell/isosplicer_native.py',
        Path('/run/user/1000/vhcell-lm-source-36y1d8px/src/cme/GillespieDSolver.cpp'),
        Path('/run/user/1000/vhcell-lm-source-36y1d8px/src/cme/CMESolver.cpp')]
    plan={'schema':'vhcell.isosplicer_native_hook_preparation.v2','status':'PREPARATION_ONLY_NO_NATIVE_ACTION',
        'source_class_execution_authorized':False,'native_gene_or_SSA_authorized':False,
        'input_SHA256':{str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):sha(p) for p in files},
        'source_class_AST_SHA256':hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest(),
        'count_envelope_from_accepted_native_operator':certificate,'source_free_factor_reset_targets':resets,
        'proposed_single_run':{'seed':20261117,'replicate':1,'source_horizon':232,'write_interval':1.,
            'hook_interval':1.,'maxSteps':5000000,'coTrsc':True,'mID':1,'cpu_cudaDevices':[],
            'source_mutations_and_return1_unchanged':True,'first_hook_strictly_less_than':1.9},
        'source_enabled_first_threshold':1.,
        'supersedes_unexecuted_preparation':'models/isosplicer_native_hook_preparation_v1.json',
        'proof_revision':'Full initialization sets nextHookTime=hookInterval before the event loop. Correct0/1 prose to1/2;234-envelope and all simulation controls unchanged. No native/source class calls.',
        'source_clock_vs_event_cap':'Require exact saved grid0..232 and positive closed dummy subsystem. Cap-only/early output remains incomplete; no exact reaction count inferred.',
        'execution_gates_still_closed':['Concrete controller/reader/wrapper implementation and pure tests',
            'Explicit current runtime/package/context pins and resource/output budgets',
            'Independent/root prelaunch review and distinct frozen native-SSA protocol'],
        'retention_policy':'Private originals untouched; bounded compressed raw preservation with exact member hashes proposed after budget review.',
        'scope':'Source-supported single-gene software/numerical gate only; no published isoform target, fit, MCF10A parameter transfer, closed factor-resource claim or physiological validation.'}
    output=ROOT/'models/isosplicer_native_hook_preparation_v2.json'
    with output.open('x') as handle:handle.write(json.dumps(plan,indent=2)+'\n')
    print(json.dumps({'preparation_SHA256':sha(output),'maximum_signed_count_bound':max(certificate['upper_bounds']),
        'source_AST_class_calls':0,'native_gene_or_SSA_calls':0}))


if __name__=='__main__':main()
