"""Exact signed-flux inventories from AST only; never evaluate model functions."""
import ast
import hashlib


def linear_flux_coefficients(node,names):
    """Accept only integer linear combinations of declared flux symbols."""
    if isinstance(node,ast.Name) and node.id in names:return {node.id:1}
    if isinstance(node,ast.Constant) and type(node.value) is int and node.value==0:return {}
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
        sign=-1 if isinstance(node.op,ast.USub) else 1
        return {name:sign*value for name,value in linear_flux_coefficients(node.operand,names).items()}
    if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub)):
        combined=linear_flux_coefficients(node.left,names)
        sign=-1 if isinstance(node.op,ast.Sub) else 1
        for name,value in linear_flux_coefficients(node.right,names).items():combined[name]=combined.get(name,0)+sign*value
        return {name:value for name,value in combined.items() if value}
    if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Mult):
        left,right=node.left,node.right
        if isinstance(right,ast.Constant) and type(right.value) is int:left,right=right,left
        if isinstance(left,ast.Constant) and type(left.value) is int:
            return {name:left.value*value for name,value in linear_flux_coefficients(right,names).items() if left.value*value}
    raise ValueError('Only exact integer linear flux arithmetic is supported')


def derivative_inventory(source,expected_sha256,class_name):
    """Inspect indexed state assignments and the returned derivative list."""
    if hashlib.sha256(source).hexdigest()!=expected_sha256:raise ValueError('Pinned source identity required')
    classes=[node for node in ast.parse(source).body if isinstance(node,ast.ClassDef) and node.name==class_name]
    if len(classes)!=1:raise ValueError('Exactly one requested source class required')
    calls=[node for node in classes[0].body if isinstance(node,ast.FunctionDef) and node.name=='__call__']
    if len(calls)!=1:raise ValueError('Exactly one requested RHS definition required')
    method=calls[0];assignments={};states={}
    for node in method.body:
        if not isinstance(node,ast.Assign) or len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name):continue
        name=node.targets[0].id
        if name in assignments:raise ValueError('Duplicate source assignment is unsupported')
        assignments[name]=node.value
        value=node.value
        if isinstance(value,ast.Subscript) and isinstance(value.value,ast.Name) and value.value.id=='y':
            if not isinstance(value.slice,ast.Constant) or type(value.slice.value) is not int or value.slice.value<0 or value.slice.value in states:
                raise ValueError('Unique nonnegative literal state indices required')
            states[value.slice.value]=name
    if not states or sorted(states)!=list(range(len(states))):raise ValueError('Contiguous source state indices required')
    order=[states[i] for i in range(len(states))]
    returns=[node for node in method.body if isinstance(node,ast.Return)]
    if len(returns)!=1 or not isinstance(returns[0].value,ast.List):raise ValueError('One explicit derivative-list return required')
    returned=returns[0].value.elts
    if len(returned)!=len(order) or any(not isinstance(node,ast.Name) or node.id!='d_'+name for node,name in zip(returned,order)):
        raise ValueError('Exact indexed state/derivative order required')
    fluxes={name for name in assignments if name.startswith('J')}
    derivatives={name:linear_flux_coefficients(assignments['d_'+name],fluxes) for name in order}
    return {'state_order':order,'fluxes':sorted(fluxes),'derivatives':derivatives,
            'fixed_parameter_fields':[node.target.id for node in classes[0].body if isinstance(node,ast.AnnAssign) and isinstance(node.target,ast.Name)],
            'flux_expressions':{name:ast.unparse(assignments[name]) for name in sorted(fluxes)},
            'source_function_calls':0}


def weighted_balance(derivatives,weights):
    """Return exact per-flux residuals of a declared signed inventory."""
    if any(name not in derivatives or type(weight) is not int for name,weight in weights.items()):
        raise ValueError('Declared states and exact integer weights required')
    total={}
    for name,weight in weights.items():
        for flux,value in derivatives[name].items():total[flux]=total.get(flux,0)+weight*value
    return {name:value for name,value in sorted(total.items()) if value}
