"""Exact source algebra only; no source function, rate or solver is evaluated."""
import ast
from fractions import Fraction
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE_SHA='10650c457a45027f4f5342d79567ea6293f8f655238bf2e62debdfa110a49ac0'
STATIC='results/ampk_rev1_static_source_audit_v1.json'
STATIC_SHA='189c3e573e6de2030281069b9357160f70b04918ee542a76028c244d5ce1a64f'
CA=['Ca','CaM','CaCaM','CaMKK','CaMKK_act']
P=['pAMPK','AMP_pAMPK','ADP_pAMPK','ATP_pAMPK']
REPORTER=['AMPKAR','pAMPKAR']
ENERGY={n:{n:1} for n in ['AMP','ADP','ATP','PCr']}
ENERGY.update({'U':{'AMPK':1,'pAMPK':1},'Bm':{'AMP_AMPK':1,'AMP_pAMPK':1},
    'Bd':{'ADP_AMPK':1,'ADP_pAMPK':1},'Bt':{'ATP_AMPK':1,'ATP_pAMPK':1}})
PAIRS={'Lm':('J1','J4','AMP','AMP_AMPK','AMP_pAMPK'),
    'Ld':('J2','J5','ADP','ADP_AMPK','ADP_pAMPK'),
    'Lt':('J3','J6','ATP','ATP_AMPK','ATP_pAMPK')}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def combine(rows,weights):
    out={}
    for state,w in weights.items():
        for flux,c in rows[state].items():out[flux]=out.get(flux,0)+w*c
    return {j:c for j,c in out.items() if c}


def polynomial(node):
    """Distribute formal integer polynomials; never substitute numerical rates."""
    if isinstance(node,ast.Name):return {(node.id,):1}
    if isinstance(node,ast.Constant) and type(node.value) is int:return {():node.value} if node.value else {}
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):return {m:-c for m,c in polynomial(node.operand).items()}
    if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub,ast.Mult)):
        a,b=polynomial(node.left),polynomial(node.right);out={}
        if isinstance(node.op,ast.Mult):
            for x,c in a.items():
                for y,d in b.items():
                    key=tuple(sorted(x+y));out[key]=out.get(key,0)+c*d
        else:
            out=dict(a);sign=-1 if isinstance(node.op,ast.Sub) else 1
            for m,c in b.items():out[m]=out.get(m,0)+sign*c
        return {m:c for m,c in out.items() if c}
    raise ValueError('Only formal integer polynomial syntax supported')


def dependencies(node,local,states,seen=frozenset()):
    if isinstance(node,ast.Name):
        if node.id in states:return {node.id}
        if node.id in seen:raise ValueError('Cyclic source assignment')
        if node.id in local:return dependencies(local[node.id],local,states,seen|{node.id})
        if node.id=='t':return {'t'}
        raise ValueError('Unknown dependency '+node.id)
    if isinstance(node,ast.Constant):return set()
    if isinstance(node,ast.Attribute) and isinstance(node.value,ast.Name) and node.value.id=='self':return set()
    if isinstance(node,ast.Subscript) and isinstance(node.value,ast.Name) and node.value.id=='args':return set()
    if isinstance(node,ast.UnaryOp):return dependencies(node.operand,local,states,seen)
    if isinstance(node,ast.BinOp):return dependencies(node.left,local,states,seen)|dependencies(node.right,local,states,seen)
    raise ValueError('Unsupported dependency syntax')


def rank(rows):
    a=[list(map(Fraction,row)) for row in rows];pivot=0
    for col in range(len(a[0])):
        found=next((i for i in range(pivot,len(a)) if a[i][col]),None)
        if found is None:continue
        a[pivot],a[found]=a[found],a[pivot];v=a[pivot][col];a[pivot]=[x/v for x in a[pivot]]
        for i in range(len(a)):
            if i!=pivot:
                v=a[i][col];a[i]=[x-v*y for x,y in zip(a[i],a[pivot])]
        pivot+=1
        if pivot==len(a):break
    return pivot


def audit(source,historical):
    if hashlib.sha256(source).hexdigest()!=SOURCE_SHA:raise ValueError('Pinned source required')
    klass=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='MM_nonessential')
    method=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=='__call__')
    local={n.targets[0].id:n.value for n in method.body if isinstance(n,ast.Assign)}
    indexed={v.slice.value:k for k,v in local.items() if isinstance(v,ast.Subscript)
             and isinstance(v.value,ast.Name) and v.value.id=='y'}
    states=[indexed[i] for i in range(19)];assert states==historical['rev1_state_order']
    matrix={}
    for state,returned in zip(states,method.body[-1].value.elts):
        terms=polynomial(local[returned.id]);assert all(len(m)==1 and m[0].startswith('J') for m in terms)
        matrix[state]={m[0]:c for m,c in terms.items()}
    assert matrix==historical['derivative_integer_coefficients']
    binding={};energy={k:combine(matrix,w) for k,w in ENERGY.items()}
    for lump,(j,k,ligand,b0,bp) in PAIRS.items():
        on='kOn'+ligand;off='kOff'+ligand
        assert not dependencies(local[on],local,set(states)) and not dependencies(local[off],local,set(states))
        expected=ast.parse(f'{on}*{ligand}*(AMPK+pAMPK)-{off}*({b0}+{bp})',mode='eval').body
        summed=ast.BinOp(left=local[j],op=ast.Add(),right=local[k])
        assert polynomial(summed)==polynomial(expected)
        binding[lump]=f'{on}*{ligand}*U-{off}*'+{'Lm':'Bm','Ld':'Bd','Lt':'Bt'}[lump]
        for row in energy.values():
            assert row.get(j,0)==row.get(k,0)
            c=row.pop(j,0);row.pop(k,None)
            if c:row[lump]=c
    allowed={'Lm','Ld','Lt','Jgly','Jhydro','JAK','Joxphos','JCK'}
    assert all(set(row)<=allowed for row in energy.values())
    deps={j:dependencies(local[j],local,set(states)) for j in local if j.startswith('J')}
    assert all(deps[j]<={'AMP','ADP','ATP','PCr'} for j in ['Jgly','Jhydro','JAK','Joxphos','JCK'])
    ca_flux=set().union(*(set(matrix[n]) for n in CA))
    assert set().union(*(deps[j] for j in ca_flux))<=set(CA)
    p_flux=set().union(*(set(matrix[n]) for n in P))
    p_deps=set().union(*(deps[j] for j in p_flux))
    assert p_deps<=set(states)-set(REPORTER)-set(CA)|{'CaMKK_act'}
    reporter_flux=set(matrix['pAMPKAR']);r_deps=set().union(*(deps[j] for j in reporter_flux))
    assert r_deps<=set(P+REPORTER)
    assert all(not(set(row)&reporter_flux) for n,row in matrix.items() if n not in REPORTER)
    invariants=[combine(ENERGY,{'AMP':1,'ADP':1,'ATP':1,'Bm':1,'Bd':1,'Bt':1}),
                combine(ENERGY,{'U':1,'Bm':1,'Bd':1,'Bt':1}),
                {'Ca':1,'CaCaM':1},{'CaM':1,'CaCaM':1},{'CaMKK':1,'CaMKK_act':1},{'AMPKAR':1,'pAMPKAR':1}]
    assert all(not combine(matrix,w) for w in invariants)
    vectors=lambda maps:[[w.get(s,0) for s in states] for w in maps]
    assert rank(vectors(invariants))==6
    transform=list(ENERGY.values())+[{s:1} for s in CA+P+REPORTER]
    assert rank(vectors(transform))==19
    return {'energy_coordinates':ENERGY,'energy_flux_rows':energy,'binding_fluxes':binding,
        'calcium_states':CA,'calcium_flux_dependencies':{j:sorted(deps[j]) for j in sorted(ca_flux)},
        'phosphorylation_states':P,'P_calcium_drivers':sorted(p_deps&set(CA)),
        'reporter_state_dependencies':sorted(r_deps),
        'transform_rank':19,'invariant_rank':6,'conditional_interior_DOF':13,
        'derivative_coefficients_sha256':hashlib.sha256(json.dumps(matrix,sort_keys=True,separators=(',',':')).encode()).hexdigest()}


if __name__=='__main__':
    assert sha(ROOT/STATIC)==STATIC_SHA
    recovery_path=ROOT/'results/ampk_source_recovery_v1.json'
    assert sha(recovery_path)=='26b46047787cd2631285bc8aac83efbb46e1f9db11b843232094df3fbf449e63'
    recovery=json.loads(recovery_path.read_text())
    source=Path(next(x['recovered_path'] for x in recovery['entries'] if x['role']=='model'))
    result=audit(source.read_bytes(),json.loads((ROOT/STATIC).read_text()))
    result.update({'passed':True,'source_sha256':SOURCE_SHA,'historical_audit_sha256':STATIC_SHA,
        'source_recovery_receipt_sha256':sha(recovery_path),'historical_source_derivative_dictionaries_equal':True,
        'source_functions_rates_solvers_or_network_calls':0,
        'scope':'Same energy initials/unchanged binding+metabolism parameters and forcing; activation-only changes. Formal coordinates, no physical stoichiometry/unit/gene claims.',
        'input_sha256':{n:sha(ROOT/n) for n in ['scripts/audit_ampk_lumping.py','tests/test_ampk_lumping.py','docs/AMPK_EXACT_BLOCK_STRUCTURE.md']}})
    output=ROOT/'results/ampk_exact_block_structure_v1.json';assert not output.exists()
    body=(json.dumps(result,separators=(',',':'))+'\n').encode()
    assert sum((ROOT/n).stat().st_size for n in result['input_sha256'])+len(body)<=16384
    with output.open('xb') as stream:stream.write(body)
    print(json.dumps({'sha256':sha(output),'receipt_bytes':len(body),'complete_bytes':sum((ROOT/n).stat().st_size for n in result['input_sha256'])+len(body)}))
