"""Static source-default arithmetic and proposed template budgets only.

This module never compiles/calls the model functions, imports LM or builds a
reaction model. Its narrow AST evaluator handles the pinned numeric defaults;
unknown syntax fails instead of being sent to Python eval/exec.
"""
import ast
import hashlib
import math
import operator


def arithmetic(node,names):
    if isinstance(node,ast.Constant) and type(node.value) in [int,float]:value=node.value
    elif isinstance(node,ast.Name) and node.id in names:value=names[node.id]
    elif isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)):
        value=arithmetic(node.operand,names)*(-1 if isinstance(node.op,ast.USub) else 1)
    elif isinstance(node,ast.BinOp) and type(node.op) in [ast.Add,ast.Sub,ast.Mult,ast.Div,ast.Pow]:
        left,right=arithmetic(node.left,names),arithmetic(node.right,names)
        if isinstance(node.op,ast.Pow) and abs(right)>16:raise ValueError('Source power exceeds narrow arithmetic domain')
        operation={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.Pow:operator.pow}[type(node.op)]
        try:value=operation(left,right)
        except ArithmeticError as error:raise ValueError('Invalid source arithmetic') from error
    elif isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in ['int','float'] and len(node.args)==1 and not node.keywords:
        value={'int':int,'float':float}[node.func.id](arithmetic(node.args[0],names))
    elif isinstance(node,ast.JoinedStr):
        pieces=[]
        for fragment in node.values:
            if isinstance(fragment,ast.Constant) and isinstance(fragment.value,str):pieces.append(fragment.value)
            elif isinstance(fragment,ast.FormattedValue) and fragment.conversion==-1:
                spec=arithmetic(fragment.format_spec,names) if fragment.format_spec else ''
                pieces.append(format(arithmetic(fragment.value,names),spec))
            else:raise ValueError('Unsupported source numeric format')
        return ''.join(pieces)
    elif isinstance(node,ast.List):return [arithmetic(item,names) for item in node.elts]
    elif isinstance(node,ast.Dict):
        if any(not isinstance(key,ast.Constant) or not isinstance(key.value,str) for key in node.keys):
            raise ValueError('Literal source parameter names required')
        keys=[key.value for key in node.keys]
        if len(keys)!=len(set(keys)):raise ValueError('Duplicate source parameter key')
        return {key:arithmetic(value,names) for key,value in zip(keys,node.values)}
    else:raise ValueError('Unsupported source arithmetic; no code evaluation allowed')
    if type(value) not in [int,float] or not math.isfinite(value):raise ValueError('Finite numeric source value required')
    return value


def default_parameters(source,expected_sha256):
    if hashlib.sha256(source).hexdigest()!=expected_sha256:raise ValueError('Exact source identity required')
    definitions=[node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef) and node.name=='setSimVars']
    if len(definitions)!=1:raise ValueError('One source default function required')
    definition=definitions[0]
    defaults=dict(zip([arg.arg for arg in definition.args.args][-len(definition.args.defaults):],definition.args.defaults))
    if set(defaults)!= {'varsFile','nucR','cellR'} or not isinstance(defaults['varsFile'],ast.Constant) or defaults['varsFile'].value is not None:
        raise ValueError('Exact default-only function interface required')
    names={key:arithmetic(defaults[key],{}) for key in ['nucR','cellR']}
    branches=[node for node in definition.body if isinstance(node,ast.If)]
    if len(branches)!=1 or ast.dump(branches[0].test)!=ast.dump(ast.parse('varsFile is None',mode='eval').body):
        raise ValueError('Explicit no-workbook defaults branch required')
    for statement in branches[0].body:
        if not isinstance(statement,ast.Assign) or len(statement.targets)!=1 or not isinstance(statement.targets[0],ast.Name):
            raise ValueError('Only simple numeric default assignments supported')
        name=statement.targets[0].id
        value=arithmetic(statement.value,names)
        if name=='simVars':
            if not isinstance(value,dict):raise ValueError('Literal default parameter dictionary required')
            parameters={key:(item[0] if isinstance(item,list) and len(item)==1 else item) for key,item in value.items()}
            if any(type(item) not in [int,float] or not math.isfinite(item) for item in parameters.values()):
                raise ValueError('Scalar numeric source defaults required')
            return {'parameters':parameters,'environment':names,'source_function_line':definition.lineno,
                    'source_function_AST_sha256':hashlib.sha256(ast.dump(definition,include_attributes=False).encode()).hexdigest(),
                    'source_function_executed':False}
        names[name]=value
    raise ValueError('Numeric source parameter dictionary not found')


def template_budget(topology,*,elongation,extra_time):
    top=topology['site_labels'];pairs=topology['allowed_splice_pairs'];length=topology['gene_length_nt']
    if (type(length) is not int or length<=0 or not top or len(top)!=len(set(top))
        or any(not isinstance(site,str) or len(site)!=1 or not site.isascii() or not site.isalpha() for site in top)):
        raise ValueError('Supported positive-length one-character source topology required')
    normalized=[tuple(pair) for pair in pairs]
    if len(set(normalized))!=len(normalized):raise ValueError('Duplicate allowed pair')
    for first,last in normalized:
        if first not in top or last not in top or not first.isupper() or not last.islower() or top.index(first)>=top.index(last):
            raise ValueError('Forward source donor/acceptor pairs required')
    if type(elongation) not in [int,float] or not math.isfinite(elongation) or elongation<=0:
        raise ValueError('Positive source elongation required')
    step=int(elongation/60)
    if step<1 or type(extra_time) not in [int,float] or not math.isfinite(extra_time) or extra_time<0:
        raise ValueError('Progressing integer source clock and finite extra horizon required')
    donors=sum(site.isupper() for site in top);acceptors=len(top)-donors;pair_count=len(pairs)
    isoforms=len(topology['defined_species']);horizon=int(length/elongation*60+extra_time)
    # These expand the pinned uniform mID=1/pb=0 template branches. They
    # predict graph dimensions and do not instantiate a source gene model.
    return {'mID':1,'pb':0,'coTrsc':True,'donors':donors,'acceptors':acceptors,'allowed_pairs':pair_count,
        'expected_species':5+isoforms+(len(top)+3)+(2*donors+acceptors+5*pair_count),
        'expected_reactions':2+1+(4*donors+acceptors+7*pair_count),
        'step_nt_per_hook':step,'completion_hook_count':length//step+1,
        'CLI_horizon_source_time':horizon,'dummy_jump_rate_per_source_time':20000,
        'expected_dummy_jumps':20000*horizon,'model_constructed':False,
        'event_expectation_is_not_a_hard_upper_bound':True}
