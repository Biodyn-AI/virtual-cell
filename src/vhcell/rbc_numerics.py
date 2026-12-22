"""Small, solver-independent content-MathML replay for a fixed kinetic source.

Only constant-volume concentration species and arithmetic rate laws are
supported. This does not infer physical units or perform time integration.
"""
import math
import xml.etree.ElementTree as ET
import numpy as np


def _tag(node):return node.tag.rsplit('}',1)[-1]


def evaluate_math(node,values):
    """Return numeric value and cancellation-aware absolute-term activity."""
    tag=_tag(node)
    if tag=='math':
        if len(node)!=1:raise ValueError('One content-MathML expression required')
        return evaluate_math(node[0],values)
    if tag in {'cn','ci'}:
        try:
            if tag=='ci':value=float(values[(node.text or '').strip()])
            elif node.get('type')=='e-notation':
                tokens=' '.join(node.itertext()).split();value=float(tokens[0])*10**int(tokens[1])
            else:value=float((node.text or '').strip())
        except (KeyError,ValueError,TypeError,OverflowError,IndexError) as error:raise ValueError('Unknown or invalid numeric symbol') from error
        if not math.isfinite(value):raise ValueError('Finite kinetic values required')
        return value,abs(value)
    if tag!='apply' or len(node)<2:raise ValueError('Unsupported content-MathML element: '+tag)
    operator=_tag(node[0]);arguments=[evaluate_math(child,values) for child in node[1:]]
    numbers=[x[0] for x in arguments];activities=[x[1] for x in arguments]
    if operator=='times':value,activity=math.prod(numbers),math.prod(activities)
    elif operator=='plus':value,activity=math.fsum(numbers),math.fsum(activities)
    elif operator=='minus' and len(numbers) in {1,2}:
        value=-numbers[0] if len(numbers)==1 else numbers[0]-numbers[1];activity=math.fsum(activities)
    elif operator=='divide' and len(numbers)==2 and numbers[1]!=0:
        value=numbers[0]/numbers[1];activity=activities[0]/abs(numbers[1])
    elif operator=='power' and len(numbers)==2 and numbers[1].is_integer() and 0<=numbers[1]<=8:
        value=numbers[0]**int(numbers[1]);activity=activities[0]**int(numbers[1])
    else:raise ValueError('Unsupported or invalid arithmetic operator: '+operator)
    if not math.isfinite(value) or not math.isfinite(activity):raise ValueError('Finite arithmetic result required')
    return value,activity


def parse_source(raw):
    """Read explicit source coordinates; reject hidden/dynamic SBML constructs."""
    root=ET.fromstring(raw);ns={'s':root.tag.split('}')[0][1:]};model=root.find('s:model',ns)
    if model is None:raise ValueError('An SBML model required')
    for name in ['Rules','Events','InitialAssignments','FunctionDefinitions']:
        if model.find('s:listOf'+name,ns) is not None:raise ValueError('Unsupported hidden/dynamic source construct')
    if model.get('conversionFactor'):raise ValueError('Conversion factors unsupported')
    compartments={}
    for item in model.findall('s:listOfCompartments/s:compartment',ns):
        value=float(item.get('size','nan'))
        if item.get('constant')!='true' or not math.isfinite(value) or value<=0:raise ValueError('Explicit constant positive compartment size required')
        compartments[item.get('id')]=value
    species={};boundary=[]
    for item in model.findall('s:listOfSpecies/s:species',ns):
        sid=item.get('id');value=float(item.get('initialConcentration','nan'))
        if not sid or sid in species or item.get('compartment') not in compartments or item.get('initialAmount') is not None or item.get('conversionFactor') or item.get('hasOnlySubstanceUnits','false')!='false':
            raise ValueError('Unique explicit concentration species required')
        if not math.isfinite(value) or value<0:raise ValueError('Finite nonnegative initial concentration required')
        fixed=item.get('boundaryCondition','false')=='true'
        if (item.get('constant','false')=='true')!=fixed:raise ValueError('Only boundary species may be constant')
        species[sid]={'initial':value,'compartment':item.get('compartment'),'volume':compartments[item.get('compartment')]}
        if fixed:boundary.append(sid)
    parameters={item.get('id'):float(item.get('value','nan')) for item in model.findall('s:listOfParameters/s:parameter',ns)}
    reactions=[];stoichiometry={};law_by_id={}
    for item in model.findall('s:listOfReactions/s:reaction',ns):
        rid=item.get('id')
        if not rid or rid in law_by_id:raise ValueError('Unique reaction IDs required')
        law=item.find('s:kineticLaw',ns)
        if law is None:raise ValueError('Explicit kinetic law required')
        locals={q.get('id'):float(q.get('value','nan')) for group in ['listOfLocalParameters','listOfParameters'] for q in law.findall('s:'+group+'/*',ns)}
        if any(not math.isfinite(v) for v in locals.values()):raise ValueError('Finite local kinetic parameters required')
        expression=next((x for x in law if _tag(x)=='math'),None)
        if expression is None:raise ValueError('Explicit content MathML required')
        column={}
        for side,sign in [('Reactants',-1),('Products',1)]:
            for ref in item.findall('s:listOf'+side+'/s:speciesReference',ns):
                sid=ref.get('species');coefficient=float(ref.get('stoichiometry','1'))
                if sid not in species or list(ref) or not math.isfinite(coefficient) or coefficient<=0:raise ValueError('Explicit finite stoichiometry required')
                column[sid]=column.get(sid,0)+sign*coefficient
        reactions.append(rid);stoichiometry[rid]=column;law_by_id[rid]=(expression,locals)
    # Reaction IDs cannot act as hidden rate symbols; direct replay has no
    # dependency on another reaction's evaluated rate or mutable parameter.
    all_symbols=set(species)|set(compartments)|set(parameters)
    if len(all_symbols)!=len(species)+len(compartments)+len(parameters) or all_symbols & set(reactions):raise ValueError('Unique global symbol identities required')
    for expression,locals in law_by_id.values():
        names={(node.text or '').strip() for node in expression.iter() if _tag(node)=='ci'}
        if not names<=all_symbols|set(locals):raise ValueError('Undefined or reaction-rate symbol in kinetic law')
        if any(name in parameters and name not in locals and not math.isfinite(parameters[name]) for name in names):raise ValueError('Referenced kinetic parameters must be finite')
        if any(_tag(node) not in {'math','apply','ci','cn','sep','times','plus','minus','divide','power'} for node in expression.iter()):raise ValueError('Unsupported content-MathML syntax')
    parsed={'species':species,'boundary':boundary,'dynamic':[x for x in species if x not in boundary],
        'compartments':compartments,'parameters':parameters,'reactions':reactions,'laws':law_by_id,'stoichiometry':stoichiometry}
    return parsed


def replay_rates(model,concentrations):
    values={**model['compartments'],**model['parameters'],**{sid:spec['initial'] for sid,spec in model['species'].items()},**concentrations}
    pairs=[evaluate_math(expression,{**values,**locals}) for expression,locals in (model['laws'][rid] for rid in model['reactions'])]
    return np.asarray([x[0] for x in pairs]),np.asarray([x[1] for x in pairs])


def concentration_rhs(model,rates,activities,species):
    rows=[];gross=[]
    for sid in species:
        if sid in model['boundary']:
            rows.append(0.0);gross.append(0.0);continue
        volume=model['species'][sid]['volume']
        coefficients=np.asarray([model['stoichiometry'][rid].get(sid,0) for rid in model['reactions']])
        rows.append(float(coefficients@rates)/volume);gross.append(float(np.abs(coefficients)@activities)/volume)
    return np.asarray(rows),np.asarray(gross)


def comparison_error(time_a,values_a,time_b,values_b,*,atol,rtol):
    if not np.array_equal(time_a,time_b) or values_a.shape!=values_b.shape or values_a.ndim!=2 or len(time_a)!=len(values_a) or not np.isfinite(values_a).all() or not np.isfinite(values_b).all():
        raise ValueError('Equal finite trajectory shapes and exact time grids required')
    # Column-wise work avoids allocating another full trajectory matrix.
    maximum=0.0
    for column in range(values_a.shape[1]):
        a,b=values_a[:,column],values_b[:,column]
        maximum=max(maximum,float(np.max(np.abs(a-b)/(atol+rtol*np.maximum(np.abs(a),np.abs(b))))))
    return maximum
