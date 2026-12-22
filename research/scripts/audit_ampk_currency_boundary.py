"""Exact source-column inventories and sampled symbolic currency coefficients."""
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
INPUTS={
    'models/ampk_reference_v1.json':'062a1b0b9d0b419e57fa71f990eedc2229105d2442be2e4e0cea375b95655dfa',
    'runs/ampk_reference_v1/summary.json':'a0253467e7c11e62cc3e4c02a0ab35508ee7cdcf09816081ae07524590941a7f',
    'results/ampk_reference_saved_independent_review_v1.json':'fbcb80c62c216a9435bc7c585c06ee1ed1e7e40433dfe2e0e815061504b8fc5b',
    'results/ampk_source_recovery_v1.json':'26b46047787cd2631285bc8aac83efbb46e1f9db11b843232094df3fbf449e63',
    'results/ampk_rev1_static_source_audit_v1.json':'189c3e573e6de2030281069b9357160f70b04918ee542a76028c244d5ce1a64f',
    'results/ampk_amount_scale_constraints_v1.json':'6560b5884fa0205e869b20b4a0bb76b542c52f8881e8da6add4d533d88282e4b'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())


def linear_terms(node, fluxes):
    """Accept only exact signed integer combinations of source flux symbols."""
    if isinstance(node,ast.Name) and node.id in fluxes:return {node.id:1}
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
        sign=-1 if isinstance(node.op,ast.USub) else 1
        return {j:sign*c for j,c in linear_terms(node.operand,fluxes).items()}
    if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub)):
        result=linear_terms(node.left,fluxes);sign=-1 if isinstance(node.op,ast.Sub) else 1
        for j,c in linear_terms(node.right,fluxes).items():result[j]=result.get(j,0)+sign*c
        return {j:c for j,c in result.items() if c}
    if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Mult):
        left,right=node.left,node.right
        if isinstance(right,ast.Constant):left,right=right,left
        if isinstance(left,ast.Constant) and type(left.value) is int:
            return {j:left.value*c for j,c in linear_terms(right,fluxes).items() if left.value*c}
    raise ValueError('Only integer linear flux expressions are supported')


def currency_weights(states):
    weights={'P_N':{'AMP':1,'ADP':2,'ATP':3,'PCr':1,
        'AMP_AMPK':1,'ADP_AMPK':2,'ATP_AMPK':3,
        'AMP_pAMPK':1,'ADP_pAMPK':2,'ATP_pAMPK':3},
        'P_A':{'pAMPK':1,'AMP_pAMPK':1,'ADP_pAMPK':1,'ATP_pAMPK':1},
        'P_R':{'pAMPKAR':1}}
    if set().union(*(set(w) for w in weights.values()))-set(states):
        raise ValueError('All named source inventory states are required')
    return weights


def weighted_derivative(matrix, weights):
    result={}
    for state,weight in weights.items():
        if type(weight) is not int:raise ValueError('Exact integer weights required')
        for flux,coefficient in matrix[state].items():
            result[flux]=result.get(flux,0)+weight*coefficient
    return {j:c for j,c in result.items() if c}


def sample_ratios(flux):
    required=[f'J{i}' for i in range(7,14)]+[f'J{i}' for i in range(18,21)]+['Jhydro']
    if any(type(flux[j]) not in (int,float) or not math.isfinite(flux[j]) for j in required):
        raise ValueError('Finite saved source fluxes required')
    FA=math.fsum(flux[f'J{i}'] for i in range(7,14))
    FR=math.fsum(flux[f'J{i}'] for i in range(18,21));hydro=flux['Jhydro']
    result={'F_A':FA,'F_R':FR,'Jhydro':hydro,'alpha':None,'beta':None,
            'status':'undefined_nonpositive_hydrolysis'}
    if hydro>0:
        alpha,beta=FA/hydro,FR/hydro
        if not all(math.isfinite(x) for x in [alpha,beta]):raise ValueError('Nonfinite sampled ratio')
        result.update({'alpha':alpha,'beta':beta,'status':'defined'})
    return result


def main():
    os.sched_setaffinity(0,{0})
    project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    cache=Path('/home/ubuntu/.cache/vhcell-ampk-recovery-v1')
    allocated=sum(p.stat().st_blocks*512 for p in [cache,*cache.rglob('*')])
    memory=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    if (project+3*1024**2+32768>=1024**3 or allocated>512*1024**2 or memory<6*1024**3
            or shutil.disk_usage(ROOT).free-(512*1024**2-allocated)-3*1024**2<=1024**3):
        raise ValueError('Existing project/cache/root-free/memory guard')
    for name,expected in INPUTS.items():
        if sha(ROOT/name)!=expected:raise ValueError('Changed accepted input: '+name)
    import numpy as np
    if {'jax','jaxlib','diffrax','equinox'}&set(sys.modules):raise ValueError('Candidate runtime must remain inactive')
    plan=read(ROOT/'models/ampk_reference_v1.json');summary=read(ROOT/'runs/ampk_reference_v1/summary.json')
    if summary.get('passed') is not True:raise ValueError('Accepted numerical reference required')
    profile=plan['profile'];states=profile['state_order'];fluxes=profile['flux_order']
    recovery=read(ROOT/'results/ampk_source_recovery_v1.json')
    original=next(r for r in recovery['entries'] if r['role']=='model')
    raw=Path(original['recovered_path']).read_bytes()
    if len(raw)!=original['bytes'] or hashlib.sha256(raw).hexdigest()!=original['sha256']:
        raise ValueError('Exact original source required')
    if hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=original['git_blob_sha1']:
        raise ValueError('Original Git blob identity changed')
    tree=ast.parse(raw)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MM_nonessential')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__call__')
    assigned={n.targets[0].id:n.value for n in method.body if isinstance(n,ast.Assign)
              and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)}
    matrix={s:linear_terms(assigned['d_'+s],set(fluxes)) for s in states}
    if matrix!=profile['derivative_coefficients']:raise ValueError('Source matrix differs from accepted reference')
    weights=currency_weights(states)
    derivatives={name:weighted_derivative(matrix,w) for name,w in weights.items()}
    expected={'P_N':{'Jgly':1,'Joxphos':1,'Jhydro':-1},
        'P_A':{**{f'J{i}':1 for i in range(7,14)},**{f'J{i}':-1 for i in range(14,18)}},
        'P_R':{'J18':1,'J19':1,'J20':1,'J21':-1}}
    if derivatives!=expected:raise ValueError('Named source inventory identity failed')
    rows={};raw_hashes={};hydro_values=[];numerator_values={'F_A':[],'F_R':[]};undefined=0
    for condition in ['standard','tight']:
        artifact=summary['artifacts'][condition];path=ROOT/artifact['path']
        if sha(path)!=artifact['sha256']:raise ValueError('Retained raw trace changed')
        raw_hashes[artifact['path']]=artifact['sha256']
        with np.load(path,allow_pickle=False) as archive:
            basal=archive['basal_signed'].copy();stress=archive['stress_signed'].copy();times=archive['times'].copy()
        if (basal.shape!=(29,) or stress.shape!=(29,68) or times.shape!=(68,)
                or not all(a.dtype==np.dtype('float64') and np.isfinite(a).all() for a in [basal,stress,times])
                or times.tolist()!=profile['diagnostic_stress_times']):
            raise ValueError('Exact finite saved-point layout required')
        points=[(0,1000.,basal)]+[(1,float(t),stress[:,i]) for i,t in enumerate(times)]
        rows[condition]=[]
        for phase,t,point in points:
            ratio=sample_ratios(dict(zip(fluxes,map(float,point))))
            rows[condition].append([phase,t,ratio['alpha'],ratio['beta']])
            undefined+=ratio['status']!='defined';hydro_values.append(ratio['Jhydro'])
            for name in numerator_values:numerator_values[name].append(ratio[name])
    defined=[row for group in rows.values() for row in group if row[2] is not None]
    ranges={name:([min(r[i] for r in defined),max(r[i] for r in defined)] if defined else None)
            for name,i in [('alpha',2),('beta',3)]}
    phase_names=['scripts/audit_ampk_currency_boundary.py','tests/test_ampk_currency_boundary.py',
                 'docs/AMPK_CURRENCY_BOUNDARY.md']
    phase={n:{'bytes':(ROOT/n).stat().st_size,'SHA256':sha(ROOT/n)} for n in phase_names}
    result={'schema':'ampk_sampled_currency_boundary_v1','created_UTC':datetime.now(timezone.utc).isoformat(),
        'passed':True,'scope':'Exact source-column algebra plus138 retained samples; no original function, JAX, solver, source-rate evaluation or trace integration.',
        'input_SHA256':INPUTS,'raw_SHA256':raw_hashes,'source_model_SHA256':original['sha256'],
        'weights':weights,'exact_weighted_derivatives':derivatives,
        'amount_contract':{'s':'Unspecified common positive amount-per-coordinate factor for the12 linked AMPK/nucleotide/PCr states, conditional on literal molecular stoichiometry.',
            'r':'Unspecified positive reporter amount-per-coordinate factor.','rho':'r/s>0, unknown; no ratio chosen.',
            'sample_expression':'(s*F_A+r*F_R)/(s*Jhydro)=alpha+rho*beta'},
        'named_forward_flows':{'F_A':[f'J{i}' for i in range(7,14)],'F_R':['J18','J19','J20']},
        'sample_columns':['phase','source_time','alpha=F_A/Jhydro','beta=F_R/Jhydro'],
        'phase_legend':['basal_terminal','stress'],'all_sample_pairs':rows,
        'sample_count':138,'defined_count':len(defined),'undefined_nonpositive_hydrolysis_count':undefined,
        'sampled_ranges':ranges,'Jhydro_sampled_range':[min(hydro_values),max(hydro_values)],
        'forward_numerator_sampled_ranges':{n:[min(v),max(v)] for n,v in numerator_values.items()},
        'limitations':[
            'All ranges apply only to the69 saved points per condition. No numerical integration, continuous maximum, accumulated total or steady-state claim.',
            'Separate coefficient maxima need not occur at the same point. All pairs are retained for any later symbolic rho analysis.',
            'Native AMPK/reporter phosphorylation has no ATP debit/ADP or Pi credit. CaMKK_act is not assigned a phosphate inventory here.',
            'UNKNOWN whether lumped Jhydro already includes these kinase costs. Ratios are not an extra ATP burden, available capacity or physical closure.',
            'Amount scales, reporter calibration, compartment/time units and mechanism ownership remain unresolved. No rate or feedback edge changed.'],
        'phase_files_before_receipt':phase,'complete_phase_cap_bytes':32768,
        'new_network_model_solver_or_original_function_calls':0}
    output=ROOT/'results/ampk_currency_boundary_v1.json'
    body=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n').encode()
    if sum(p['bytes'] for p in phase.values())+len(body)>32768:raise ValueError('Complete32KiB phase cap exceeded')
    for name,expected_hash in INPUTS.items():
        if sha(ROOT/name)!=expected_hash:raise ValueError('Input changed during audit')
    with output.open('xb') as stream:stream.write(body)
    print(json.dumps({'receipt':str(output.relative_to(ROOT)),'SHA256':sha(output),'bytes':len(body),
        'complete_phase_bytes':sum(p['bytes'] for p in phase.values())+len(body),'ranges':ranges,'undefined':undefined}))


if __name__=='__main__':main()
