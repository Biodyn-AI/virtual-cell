"""Read-only AST observations for the pinned AMPK source-coordinate reference."""
import ast
import copy
import hashlib
import math

from .ampk_source_audit import derivative_inventory

FLUXES=[f'J{i}' for i in range(1,22)]+[
    'JCa','JCaMKK_act','JCaMKK_dephos','Jgly','Jhydro','JAK','Joxphos','JCK']

# Positive/negative directions follow the SIGN of the source J variable.
# In particular positive JCK uses source num_revCK, not num_forCK.
REVERSIBLE={
    'J1':('kOnAMP*AMP*AMPK-kOffAMP*AMP_AMPK','kOnAMP*AMP*AMPK','kOffAMP*AMP_AMPK'),
    'J2':('kOnADP*ADP*AMPK-kOffADP*ADP_AMPK','kOnADP*ADP*AMPK','kOffADP*ADP_AMPK'),
    'J3':('kOnATP*ATP*AMPK-kOffATP*ATP_AMPK','kOnATP*ATP*AMPK','kOffATP*ATP_AMPK'),
    'J4':('kOnAMP*AMP*pAMPK-kOffAMP*AMP_pAMPK','kOnAMP*AMP*pAMPK','kOffAMP*AMP_pAMPK'),
    'J5':('kOnADP*ADP*pAMPK-kOffADP*ADP_pAMPK','kOnADP*ADP*pAMPK','kOffADP*ADP_pAMPK'),
    'J6':('kOnATP*ATP*pAMPK-kOffATP*ATP_pAMPK','kOnATP*ATP*pAMPK','kOffATP*ATP_pAMPK'),
    'JCa':('kOnCaM*Ca**3*CaM-kOffCaM*CaCaM','kOnCaM*Ca**3*CaM','kOffCaM*CaCaM'),
    'JAK':('(num_for-num_rev)/den_ak','num_for/den_ak','num_rev/den_ak'),
    'JCK':('(num_revCK-num_forCK)/den_ck','num_revCK/den_ck','num_forCK/den_ck'),
}


def expression(text):return ast.parse(text,mode='eval').body


def activity_pair(name,source_expression):
    """Exact source formula assertions; all other source Js are nonnegative rates."""
    if name not in FLUXES:raise ValueError('Unregistered source flux')
    if name not in REVERSIBLE:
        # J7..J21, CaMKK activation/dephosphorylation, glycolysis, hydrolysis and
        # oxphos have positive coefficients/denominators on the declared domain.
        # Preserve the already evaluated source J, rather than recompute it.
        return ast.Name(id=name,ctx=ast.Load()),ast.Constant(value=0.)
    formula,positive,negative=REVERSIBLE[name]
    if ast.dump(source_expression,include_attributes=False)!=ast.dump(expression(formula),include_attributes=False):
        raise ValueError('Pinned reversible flux formula changed: '+name)
    return expression(positive),expression(negative)


def extract_reference(source,expected_sha256,class_name='MM_nonessential'):
    """Inspect an original class and clone only its pure RHS assignment prefix."""
    if hashlib.sha256(source).hexdigest()!=expected_sha256:
        raise ValueError('Pinned class source hash required')
    tree=ast.parse(source)
    classes=[node for node in tree.body if isinstance(node,ast.ClassDef) and node.name==class_name]
    if len(classes)!=1:raise ValueError('Exactly one source class required')
    original=classes[0];class_node=copy.deepcopy(original)
    method=next(node for node in original.body if isinstance(node,ast.FunctionDef) and node.name=='__call__')
    if ([arg.arg for arg in method.args.args]!=['self','t','y','args']
            or method.decorator_list or method.args.defaults or method.args.vararg or method.args.kwarg):
        raise ValueError('Unexpected source RHS signature')
    assignments={};parameters={};flux_order=[]
    for node in method.body[:-1]:
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):continue
        if not isinstance(node,ast.Assign) or len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name):
            raise ValueError('RHS must use local assignments only; no mutation')
        name=node.targets[0].id
        if name in assignments:raise ValueError('Duplicate source local assignment')
        assignments[name]=node.value
        if any(isinstance(item,(ast.Call,ast.NamedExpr,ast.Lambda)) for item in ast.walk(node.value)):
            raise ValueError('Unreviewed source call or mutation in observation prefix')
        value=node.value
        if isinstance(value,ast.Subscript) and isinstance(value.value,ast.Name) and value.value.id=='args':
            if not isinstance(value.slice,ast.Constant) or type(value.slice.value) is not int:
                raise ValueError('Literal source parameter indices required')
            index=value.slice.value
            if index in parameters or index<0:raise ValueError('Duplicate/negative parameter index')
            parameters[index]=name
        if name.startswith('J'):flux_order.append(name)
    if sorted(parameters)!=list(range(len(parameters))):raise ValueError('Contiguous parameter indices required')
    inventory=derivative_inventory(source,expected_sha256,class_name)
    positive=[];negative=[]
    for name in flux_order:
        p,n=activity_pair(name,assignments[name]);positive.append(p);negative.append(n)
    observation=copy.deepcopy(method);observation.name='source_flux_observations'
    observation.body[-1]=ast.copy_location(ast.Return(value=ast.Tuple(elts=[
        ast.List(elts=[ast.Name(id=name,ctx=ast.Load()) for name in flux_order],ctx=ast.Load()),
        ast.List(elts=positive,ctx=ast.Load()),ast.List(elts=negative,ctx=ast.Load())],ctx=ast.Load())),method.body[-1])
    prefix=lambda body:ast.dump(ast.Module(body=body,type_ignores=[]),include_attributes=True)
    same_prefix=prefix(observation.body[:-1])==prefix(method.body[:-1])
    same_class=ast.dump(class_node,include_attributes=True)==ast.dump(original,include_attributes=True)
    if not same_prefix or not same_class:raise ValueError('Source AST was changed')
    return {'class_node':class_node,'flux_node':observation,
        'class_ast_sha256':hashlib.sha256(ast.dump(original,include_attributes=False).encode()).hexdigest(),
        'flux_ast_sha256':hashlib.sha256(ast.dump(observation,include_attributes=False).encode()).hexdigest(),
        'state_order':inventory['state_order'],'parameter_order':[parameters[i] for i in range(len(parameters))],
        'constructor_order':inventory['fixed_parameter_fields'],'flux_order':flux_order,
        'flux_expressions':inventory['flux_expressions'],
        'derivative_coefficients':inventory['derivatives'],'prefix_equal':same_prefix,'class_ast_unchanged':same_class,
        'activity_definitions':{name:{'positive':ast.unparse(p),'negative':ast.unparse(n)}
            for name,p,n in zip(flux_order,positive,negative)}}


def validate_profile_order(info,model,metabolism):
    if (list(model['init_conds'])!=info['state_order'] or model['params']!=info['parameter_order']
            or list(model['nominal_params'])!=info['parameter_order']
            or list(metabolism['metab_params_basal'])!=info['constructor_order']
            or list(metabolism['metab_params_stress'])!=info['constructor_order']):
        raise ValueError('Exact source dictionary/constructor/state/parameter order required')
    for mapping in [model['init_conds'],model['nominal_params'],metabolism['metab_params_basal'],metabolism['metab_params_stress']]:
        if any(type(value) not in (int,float) or not math.isfinite(value) for value in mapping.values()):
            raise ValueError('Finite numeric source literals required')
