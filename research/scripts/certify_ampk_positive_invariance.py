"""Structural source certificate, without evaluating any kinetic activity."""
import ast
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
PLAN='models/ampk_reference_v1.json'
PLAN_SHA='062a1b0b9d0b419e57fa71f990eedc2229105d2442be2e4e0cea375b95655dfa'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def linear_terms(node, fluxes):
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
    raise ValueError('Unsupported noninteger/nonlinear derivative expression')


class SignProof:
    """An algebraic sign/zero proof on the declared closed domain, not samples."""
    def __init__(self,states,arguments,fields,assignments):
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0
               for v in [*arguments.values(),*fields.values()]):
            raise ValueError('Literal finite positive parameters required')
        if fields.get('n',0)<=1:raise ValueError('Source fractional exponent must exceed1')
        self.states=set(states);self.arguments=arguments;self.fields=fields;self.assignments=assignments
        self.denominators=set();self.exponents=set();self.resolved=set()

    def sign(self,node,zero=None,upper=False,trail=frozenset()):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float) and node.value>=0:
            return 'positive' if node.value>0 else 'zero'
        if isinstance(node,ast.Name):
            name=node.id
            if name in self.states:
                return 'zero' if name==zero else ('positive' if upper and name=='PCr' else 'nonnegative')
            if name in self.arguments:return 'positive'
            if name in self.assignments and name not in trail:
                self.resolved.add(name)
                return self.sign(self.assignments[name],zero,upper,trail|{name})
            raise ValueError('Unproved symbol or cyclic assignment: '+name)
        if isinstance(node,ast.Attribute) and isinstance(node.value,ast.Name) and node.value.id=='self' and node.attr in self.fields:
            return 'positive'
        if not isinstance(node,ast.BinOp):raise ValueError('Unsupported sign-proof syntax')
        # Cr is an algebraic complement, not a new state or a rate alteration.
        if (isinstance(node.op,ast.Sub) and isinstance(node.left,ast.Attribute)
                and isinstance(node.left.value,ast.Name) and node.left.value.id=='self'
                and node.left.attr=='TCr' and isinstance(node.right,ast.Name) and node.right.id=='PCr'):
            return 'zero' if upper else ('positive' if zero=='PCr' else 'nonnegative')
        if isinstance(node.op,ast.Pow):
            if isinstance(node.right,ast.Constant) and type(node.right.value) in (int,float):
                exponent=node.right.value
                if exponent<1 or int(exponent)!=exponent:raise ValueError('Unproved noninteger power')
            elif (isinstance(node.right,ast.Attribute) and isinstance(node.right.value,ast.Name)
                  and node.right.value.id=='self' and node.right.attr=='n'):
                exponent=self.fields['n']
            else:raise ValueError('Unproved exponent')
            self.exponents.add(exponent)
            return self.sign(node.left,zero,upper,trail)
        left=self.sign(node.left,zero,upper,trail);right=self.sign(node.right,zero,upper,trail)
        if isinstance(node.op,ast.Add):
            return 'positive' if 'positive' in (left,right) else ('zero' if left==right=='zero' else 'nonnegative')
        if isinstance(node.op,ast.Mult):
            return 'zero' if 'zero' in (left,right) else ('positive' if left==right=='positive' else 'nonnegative')
        if isinstance(node.op,ast.Div):
            if right!='positive':raise ValueError('Denominator is not proved strictly positive')
            self.denominators.add(ast.unparse(node.right))
            return left
        raise ValueError('Unproved subtraction or arithmetic operation')


def certify_direction(checker, activity, consumed):
    kind=checker.sign(activity)
    if kind not in ('positive','nonnegative','zero'):raise ValueError('Nonnegative activity not proved')
    for state in consumed:
        if checker.sign(activity,zero=state)!='zero':raise ValueError('Outgoing activity fails zero face: '+state)
    return kind


def coordinate_bounds(states,pools,totals,TCr):
    if any(type(w) is not int or w<=0 for weights in pools.values() for w in weights.values()):
        raise ValueError('Nonnegative inventories require positive integer weights')
    result={}
    for state in states:
        candidates=[totals[n]/weights[state] for n,weights in pools.items() if weights.get(state,0)>0]
        if state=='PCr':candidates.append(TCr)
        if not candidates:raise ValueError('Unbounded uncovered coordinate: '+state)
        result[state]=min(candidates)
    return result


def main():
    os.sched_setaffinity(0,{0})
    if sha(ROOT/PLAN)!=PLAN_SHA:raise ValueError('Accepted source-coordinate profile changed')
    if sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())+3*1024**2+32768>=1024**3 or shutil.disk_usage(ROOT).free<=1024**3:
        raise ValueError('Existing project/root free resource guard')
    plan=json.loads((ROOT/PLAN).read_bytes());profile=plan['profile']
    source=next(r for r in profile['source_pins'] if r['role']=='model')
    if sha(source['path'])!=source['sha256']:raise ValueError('Original source changed')
    tree=ast.parse(Path(source['path']).read_bytes())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MM_nonessential')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__call__')
    assignments={n.targets[0].id:n.value for n in method.body if isinstance(n,ast.Assign)
                 and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)}
    states=profile['state_order'];fluxes=profile['flux_order'];arguments=profile['nominal_parameters']
    args_order={n.value.slice.value:n.targets[0].id for n in method.body if isinstance(n,ast.Assign)
        and isinstance(n.value,ast.Subscript) and isinstance(n.value.value,ast.Name) and n.value.value.id=='args'}
    fixed_order=[n.target.id for n in cls.body if isinstance(n,ast.AnnAssign)]
    if [args_order[i] for i in range(27)]!=list(arguments) or fixed_order!=profile['constructor_order']:
        raise ValueError('Literal27/18 source parameter identity/order required')
    matrix={s:linear_terms(assignments['d_'+s],set(fluxes)) for s in states}
    if matrix!=profile['derivative_coefficients'] or matrix['PCr']!={'JCK':1}:raise ValueError('Source matrix changed')
    reversible={f'J{i}' for i in range(1,7)}|{'JCa','JAK','JCK'};directions=[]
    for name in fluxes:
        expression=assignments[name]
        if name in reversible:
            denominator=None
            if isinstance(expression,ast.BinOp) and isinstance(expression.op,ast.Div):
                denominator=expression.right;expression=expression.left
            if not isinstance(expression,ast.BinOp) or not isinstance(expression.op,ast.Sub):
                raise ValueError('Reversible subtraction structure changed')
            positive,negative=expression.left,expression.right
            if denominator is not None:
                positive=ast.BinOp(left=positive,op=ast.Div(),right=denominator)
                negative=ast.BinOp(left=negative,op=ast.Div(),right=denominator)
            directions.extend([(name,1,positive),(name,-1,negative)])
        else:directions.append((name,1,expression))
    if len(directions)!=38:raise ValueError('Exact38 directed activities required')
    certificates=[];denominators=set();exponents=set();parameter_sets={}
    for regime in ['basal','stress']:
        fixed=profile['metabolism']['metab_params_'+regime]
        if len(arguments)+len(fixed)!=45 or fixed['n']!=2.568:raise ValueError('Literal45 parameters/n required')
        checker=SignProof(states,arguments,fixed,assignments)
        entries=[]
        for name,sign,activity in directions:
            consumed=[s for s in states if sign*matrix[s].get(name,0)<0]
            kind=certify_direction(checker,activity,consumed)
            entries.append([name,sign,consumed,kind,ast.unparse(activity)])
        forward=next(e for n,s,e in directions if n=='JCK' and s==1)
        reverse=next(e for n,s,e in directions if n=='JCK' and s==-1)
        if checker.sign(forward,upper=True)!='zero' or checker.sign(reverse,upper=True) not in ('nonnegative','positive','zero'):
            raise ValueError('PCr upper-face inward condition not proved')
        intermediates=set(assignments)-set(states)-set(arguments)-set(fluxes)-{'d_'+s for s in states}
        if intermediates-checker.resolved:raise ValueError('Unreviewed intermediate expression')
        if certificates and entries!=certificates:raise ValueError('Regime structural certificate changed')
        certificates=entries;denominators|=checker.denominators;exponents|=checker.exponents
        parameter_sets[regime]={'arguments':arguments,'fixed':fixed}
    pools=profile['pools']
    if len(pools)!=6:raise ValueError('Six source invariants required')
    residuals={}
    for name,weights in pools.items():
        residual={j:sum(w*matrix[s].get(j,0) for s,w in weights.items()) for j in fluxes}
        residuals[name]={j:c for j,c in residual.items() if c}
        if residuals[name]:raise ValueError('Formal invariant failed')
    initial={s:Fraction.from_float(float(v)) for s,v in profile['initials'].items()}
    TCr=Fraction.from_float(float(profile['metabolism']['metab_params_basal']['TCr']))
    if any(v<0 for v in initial.values()) or not 0<=initial['PCr']<=TCr:raise ValueError('Nonnegative source initial/domain required')
    totals={n:sum((w*initial[s] for s,w in weights.items()),Fraction(0)) for n,weights in pools.items()}
    basal_bounds=coordinate_bounds(states,pools,totals,TCr)
    reset=Fraction.from_float(float(profile['calcium_reset_singleton'][0]))
    if reset!=Fraction(1,4) or profile['calcium_state_index']!=states.index('Ca'):raise ValueError('Exact Ca-only reset required')
    if pools['formal_Ca']!={'Ca':1,'CaCaM':1}:raise ValueError('Formal Ca inventory changed')
    stress_totals=dict(totals);stress_totals['formal_Ca']=reset+basal_bounds['CaCaM']
    stress_bounds=coordinate_bounds(states,pools,stress_totals,TCr)
    files=['scripts/certify_ampk_positive_invariance.py','tests/test_ampk_positive_invariance.py','docs/AMPK_POSITIVE_INVARIANCE.md']
    phase={n:{'bytes':(ROOT/n).stat().st_size,'SHA256':sha(ROOT/n)} for n in files}
    result={'schema':'ampk_literal_continuous_ODE_positive_invariance_v1','created_UTC':datetime.now(timezone.utc).isoformat(),
        'passed':True,'source_SHA256':source['sha256'],'profile_SHA256':PLAN_SHA,
        'scope':'Structural exact source-column/sign/zero certificate only. No kinetic activity evaluation, source function, JAX, model integration, sampling or physical-unit assignment.',
        'domain':'All19 coordinates nonnegative;0<=PCr<=TCr=39.',
        'literal_parameter_sets':parameter_sets,'directed_activity_count':38,
        'direction_columns':['source_J','direction_sign','consumed_and_zero_verified_states','base_sign','activity_expression'],
        'directions':certificates,'consumed_state_zero_face_checks_per_regime':sum(len(r[2]) for r in certificates),
        'PCr_upper_face':'AtPCr=TCr,Cr=0: positiveJCKactivity=0; reverse>=0;dPCr=-reverse<=0.',
        'strictly_positive_denominators':sorted(denominators),'power_exponents':sorted(exponents),
        'all_nonlinear_intermediates_traversed':True,'formal_invariant_per_flux_residuals':residuals,
        'formal_totals_initial_exact_binary64_reals':{n:str(v) for n,v in totals.items()},
        'basal_coordinate_upper_bounds_exact':{s:str(v) for s,v in basal_bounds.items()},
        'postreset_coordinate_upper_bounds_exact':{s:str(v) for s,v in stress_bounds.items()},
        'reset':'Ca becomes.25; all other coordinates unchanged. FormalCa_new=.25+CaCaM_basal<=.25+basal_bound(CaCaM). Other five totals remain unchanged.',
        'regularity':'Integer powers and affine Cr are smooth; ADP^2.568 is relativelyC1 at0 with right derivative0. Every denominator is strictlypositive, so the vector field is locallyLipschitz on the closed domain and uniformlyLipschitz on each bounding box.',
        'existence_uniqueness_conclusion':'Nonnegative outgoing activities vanish on consumed-state faces and PCr upper face points inward. A sufficientlysmall explicitEuler proof step preserves nonnegativity/PCr bounds; exact affine invariants preserve the compact polytope. Lipschitz Euler limits give a unique solution for every finite horizon, hence globalforward existence for each of the two literal regimes. This is a mathematical proof argument, not an executed Euler simulation.',
        'limitations':['Not a numerical-integrator positivity, step-size or floating-point guarantee.',
            'Only the pinned literal45 positive parameters and both sourcekGly regimes; no claim for arbitrary/posterior parameters.',
            'No negative-ADP rate is defined or evaluated. NoCa**3 ligand stoichiometry or physical moiety/volume/molar scale follows.',
            'No phosphorylation ATP/Pi closure or new feedback mechanism is supplied.'],
        'phase_files_before_receipt':phase,'complete_phase_cap_bytes':32768,
        'new_network_source_function_JAX_solver_or_rate_calls':0}
    output=ROOT/'results/ampk_positive_invariance_v1.json'
    body=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n').encode()
    if sum(v['bytes'] for v in phase.values())+len(body)>32768:raise ValueError('Complete32KiB proof phase cap exceeded')
    if sha(ROOT/PLAN)!=PLAN_SHA or sha(source['path'])!=source['sha256']:raise ValueError('Input changed during proof')
    with output.open('xb') as stream:stream.write(body)
    print(json.dumps({'receipt':str(output.relative_to(ROOT)),'SHA256':sha(output),'bytes':len(body),
        'complete_phase_bytes':sum(v['bytes'] for v in phase.values())+len(body),'directions':38,
        'zero_faces':sum(len(r[2]) for r in certificates),'denominators':len(denominators)}))


if __name__=='__main__':main()
