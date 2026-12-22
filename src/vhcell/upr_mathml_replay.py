"""Restricted independent MathML replay for the audited UPR source grammar.

This reads expressions and saved scalar coordinates. It neither constructs a
native model nor integrates trajectories. Function arguments have lexical
scope; assignment rules take precedence over their stored parameter values.
Unsupported SBML updates and MathML operators fail closed.
"""
import math
from numbers import Real
import xml.etree.ElementTree as ET

MATH='http://www.w3.org/1998/Math/MathML'


class MathMLError(ValueError):
    """An unsupported expression, binding or active numeric domain."""


def _kind(node):
    if not isinstance(node.tag,str) or not node.tag.startswith('{'+MATH+'}'):
        raise MathMLError('Expected the MathML namespace')
    return node.tag.split('}',1)[1]


def _number(value):
    if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value):
        raise MathMLError('One finite real scalar required')
    return float(value)


def _acyclic(graph):
    active=set();done=set()
    def visit(name):
        if name in active:raise MathMLError('Cyclic expression dependencies')
        if name in done:return
        active.add(name)
        for other in graph[name]:visit(other)
        active.remove(name);done.add(name)
    for name in graph:visit(name)


class MathML:
    """The source's scalar arithmetic, Boolean guards and lambda functions."""
    def __init__(self,functions=None):
        self.functions={}
        for name,expression in (functions or {}).items():
            node=expression
            if _kind(node)=='math':
                if len(node)!=1:raise MathMLError('One function expression required')
                node=node[0]
            if _kind(node)!='lambda' or len(node)<1:raise MathMLError('Explicit lambda required')
            formals=[]
            for bvar in list(node)[:-1]:
                if _kind(bvar)!='bvar' or len(bvar)!=1 or _kind(bvar[0])!='ci':
                    raise MathMLError('One identifier per formal argument required')
                formals.append((bvar[0].text or '').strip())
            if not all(formals) or len(set(formals))!=len(formals):raise MathMLError('Distinct nonempty formal arguments required')
            self.functions[name]=(tuple(formals),node[-1])
        graph={}
        for name,(formals,body) in self.functions.items():
            self.inspect(body,set(formals))
            graph[name]={n[0].text.strip() for n in body.iter() if _kind(n)=='apply' and len(n) and _kind(n[0])=='ci'}
        _acyclic(graph)

    @staticmethod
    def constant(node):
        if len(node):
            if (node.get('type')!='e-notation' or len(node)!=1 or _kind(node[0])!='sep'):
                raise MathMLError('Unsupported numeric constant encoding')
            value=float((node.text or '').strip()+'e'+(node[0].tail or '').strip())
        else:value=float((node.text or '').strip())
        return _number(value)

    def inspect(self,node,allowed=None):
        """Validate grammar/free names without evaluating source equations."""
        kind=_kind(node);children=list(node)
        if kind=='math':
            if len(children)!=1:raise MathMLError('One MathML expression required')
            return self.inspect(children[0],allowed)
        if kind=='cn':
            try:self.constant(node)
            except (ValueError,OverflowError) as error:raise MathMLError('Invalid constant') from error
            return set()
        if kind=='ci':
            name=(node.text or '').strip()
            if not name or children or (allowed is not None and name not in allowed):
                raise MathMLError('Unknown or nonlexical variable: '+name)
            return {name}
        if kind=='piecewise':
            if not children or _kind(children[-1])!='otherwise' or len(children[-1])!=1:
                raise MathMLError('One final otherwise branch required')
            names=set()
            for piece in children[:-1]:
                if _kind(piece)!='piece' or len(piece)!=2:raise MathMLError('Value/condition pair required')
                for value in piece:names|=self.inspect(value,allowed)
            return names|self.inspect(children[-1][0],allowed)
        if kind!='apply' or not children:raise MathMLError('Unsupported MathML node: '+kind)
        head=children[0];operator=_kind(head);args=children[1:]
        if operator=='ci':
            name=(head.text or '').strip()
            if name not in self.functions or len(args)!=len(self.functions[name][0]):
                raise MathMLError('Unknown function or wrong arity: '+name)
        elif operator in ('plus','times'):
            if not args:raise MathMLError('Nonempty arithmetic operands required')
        elif operator=='minus':
            if len(args) not in (1,2):raise MathMLError('Unary/binary minus required')
        elif operator in ('divide','power','eq'):
            if len(args)!=2:raise MathMLError('Binary operator required')
        elif operator=='and':
            if len(args)<2:raise MathMLError('At least two Boolean operands required')
        elif operator=='root':
            if (len(args)!=2 or _kind(args[0])!='degree' or len(args[0])!=1
                    or _kind(args[0][0])!='cn' or self.constant(args[0][0])!=2):
                raise MathMLError('Only explicit square roots are supported')
            args=args[1:]
        else:raise MathMLError('Unsupported MathML operator: '+operator)
        names=set()
        for value in args:names|=self.inspect(value,allowed)
        return names

    def evaluate(self,node,resolve):
        self.inspect(node)
        try:return self._value(node,resolve)
        except MathMLError:raise
        except (ArithmeticError,KeyError,TypeError,ValueError) as error:
            raise MathMLError('Invalid active scalar expression') from error

    def _value(self,node,resolve):
        kind=_kind(node);children=list(node)
        if kind=='math':return self._value(children[0],resolve)
        if kind=='cn':return self.constant(node)
        if kind=='ci':return _number(resolve(node.text.strip()))
        if kind=='piecewise':
            for piece in children[:-1]:
                condition=self._value(piece[1],resolve)
                if type(condition) is not bool:raise MathMLError('Boolean piecewise condition required')
                if condition:return self._value(piece[0],resolve)
            return self._value(children[-1][0],resolve)
        head=children[0];operator=_kind(head);args=children[1:]
        if operator=='and':
            for arg in args:
                condition=self._value(arg,resolve)
                if type(condition) is not bool:raise MathMLError('Boolean and operand required')
                if not condition:return False
            return True
        if operator=='root':return _number(math.sqrt(_number(self._value(args[1],resolve))))
        values=[_number(self._value(arg,resolve)) for arg in args]
        if operator=='ci':
            formals,body=self.functions[head.text.strip()]
            local=dict(zip(formals,values))
            return self._value(body,local.__getitem__)
        if operator=='eq':return values[0]==values[1]
        if operator=='plus':value=sum(values)
        elif operator=='times':value=math.prod(values)
        elif operator=='minus':value=-values[0] if len(values)==1 else values[0]-values[1]
        elif operator=='divide':value=values[0]/values[1]
        elif operator=='power':value=math.pow(values[0],values[1])
        else:raise MathMLError('Unsupported active operator')
        return _number(value)


class SBMLExpressions:
    """Compile the source's fixed-parameter, assignment-rule expression subset."""
    def __init__(self,xml):
        root=ET.fromstring(xml) if isinstance(xml,(str,bytes)) else xml
        namespace=root.tag.split('}')[0][1:];ns={'s':namespace,'m':MATH}
        model=root.find('s:model',ns)
        if model is None:raise MathMLError('SBML model element required')
        get=lambda tag:list(model.find('s:'+tag,ns) or [])
        if get('listOfEvents') or get('listOfInitialAssignments'):
            raise MathMLError('Events/initial assignments are unsupported')
        compartments=get('listOfCompartments');species=get('listOfSpecies');parameters=get('listOfParameters')
        self.species=[x.get('id') for x in species]
        self.initial_species={x.get('id'):_number(float(x.get('initialAmount'))) for x in species}
        if any(x.get('constant','false')!='false' or x.get('boundaryCondition','false')!='false' for x in species):
            raise MathMLError('Dynamic amount species required')
        if any(x.get('hasOnlySubstanceUnits','false')!='true' for x in species):raise MathMLError('Amount-mode source species required')
        self.constants={x.get('id'):_number(float(x.get('value'))) for x in parameters if x.get('constant','true')=='true'}
        self.parameter_ids=set(self.constants)
        for compartment in compartments:
            if compartment.get('constant','true')!='true':raise MathMLError('Fixed compartments required')
            self.constants[compartment.get('id')]=_number(float(compartment.get('size')))
        definitions=get('listOfFunctionDefinitions')
        function_map={x.get('id'):x.find('m:math',ns) for x in definitions}
        if len(function_map)!=len(definitions):raise MathMLError('Duplicate function identifier')
        self.math=MathML(function_map);self.rules={}
        for rule in get('listOfRules'):
            if rule.tag!='{'+namespace+'}assignmentRule':raise MathMLError('Only assignment rules are supported')
            name=rule.get('variable')
            if name in self.rules or name in self.constants or name in self.species:raise MathMLError('Invalid assignment target')
            self.rules[name]=rule.find('m:math',ns)
        targets={x.get('id') for x in parameters if x.get('constant','true')=='false'}
        if targets!=set(self.rules):raise MathMLError('Every changing parameter needs exactly one assignment rule')
        self.assignment_order=list(self.rules);self.rates={};self.stoichiometry={}
        for reaction in get('listOfReactions'):
            name=reaction.get('id');law=reaction.find('s:kineticLaw',ns)
            if law is None or name in self.rates or law.find('s:listOfParameters',ns) is not None:
                raise MathMLError('Explicit unique rates without local parameters required')
            self.rates[name]=law.find('m:math',ns);column={}
            for sign,tag in [(-1,'listOfReactants'),(1,'listOfProducts')]:
                refs=reaction.find('s:'+tag,ns)
                for ref in [] if refs is None else refs:
                    sid=ref.get('species')
                    if sid not in self.species or len(ref):raise MathMLError('Fixed numeric species stoichiometry required')
                    column[sid]=column.get(sid,0.)+sign*float(ref.get('stoichiometry','1'))
            self.stoichiometry[name]={k:v for k,v in column.items() if v}
        self.reaction_order=list(self.rates)
        known=set(self.constants)|set(self.species)|set(self.rules);graph={}
        for name,node in self.rules.items():graph[name]=self.math.inspect(node,known)&set(self.rules)
        _acyclic(graph)
        for node in self.rates.values():self.math.inspect(node,known)

    def evaluate(self,species,overrides=None):
        if set(species)!=set(self.species):raise MathMLError('One value for every exact source species required')
        state={k:_number(v) for k,v in species.items()};parameters=dict(self.constants)
        overrides=overrides or {}
        if not set(overrides)<=self.parameter_ids:raise MathMLError('Only constant parameters may be overridden')
        for name,value in overrides.items():parameters[name]=_number(value)
        cache={};active=set()
        def resolve(name):
            if name in self.rules:
                if name in active:raise MathMLError('Recursive assignment')
                if name not in cache:
                    active.add(name);cache[name]=self.math.evaluate(self.rules[name],resolve);active.remove(name)
                return cache[name]
            if name in state:return state[name]
            return parameters[name]
        assignments={n:resolve(n) for n in self.assignment_order}
        rates={n:self.math.evaluate(self.rates[n],resolve) for n in self.reaction_order}
        return assignments,rates
