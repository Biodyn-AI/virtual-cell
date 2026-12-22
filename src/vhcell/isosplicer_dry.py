"""Strict in-memory recording of source CME calls; no native model or writer.

Raw API arguments retain source order and default volume=None. Exact duplicate
reaction triples are recorded and skipped as in the pinned CME.py. Unsupported
inputs reject instead of reaching its permissive/unsafe branches.
"""
import ast
import hashlib
import math
import numbers


class CMERecorder:
    def __init__(self,volume=None,name='unnamed'):
        if volume is not None or not isinstance(name,str) or not name:
            raise ValueError('Only explicit source default volume=None/name supported')
        self.volume=volume;self.name=name;self.species_id=[];self.particleMap={}
        self.initial_counts={};self.raw_reaction_calls=[];self.reactions=[];self.exact_duplicate_calls=[]

    def defineSpecies(self,species):
        if type(species) is not list or not species or any(not isinstance(name,str) or not name for name in species):
            raise ValueError('Nonempty literal species-name list required')
        if len(set(species))!=len(species) or set(species)&set(self.species_id):raise ValueError('Duplicate species identity')
        for name in species:
            self.species_id.append(name);self.particleMap[name]=len(self.species_id);self.initial_counts[name]=0

    def addParticles(self,species,count=1):
        if species not in self.initial_counts or type(count) is not int or not 0<=count<2**31:
            raise ValueError('Defined species and signed-HDF5-safe integer count required')
        if self.initial_counts[species]+count>=2**31:raise ValueError('Initial count accumulation exceeds signed HDF5 range')
        self.initial_counts[species]+=count

    def _references(self,value,reactant=False):
        if isinstance(value,str):names=() if value=='' else (value,)
        elif type(value) is tuple:
            if reactant and len(value)!=2:raise ValueError('Native tuple reactants require exactly two entries')
            names=value
        else:raise ValueError('Only native string/tuple reaction references supported')
        if any(not isinstance(name,str) or name not in self.initial_counts for name in names):
            raise ValueError('Reaction references an undefined species')
        return names

    def addReaction(self,reactant,product,rate):
        self._references(reactant,True);self._references(product)
        if isinstance(rate,bool) or not isinstance(rate,numbers.Real) or not math.isfinite(rate) or rate<0:
            raise ValueError('Finite nonnegative numeric source rate required')
        entry={'reactant':reactant,'product':product,'rate':float(rate)}
        self.raw_reaction_calls.append(entry)
        if entry in self.reactions:self.exact_duplicate_calls.append(len(self.raw_reaction_calls)-1)
        else:self.reactions.append(entry)


def canonical_reactions(reactions):
    entries=[]
    for reaction in reactions:
        unpack=lambda item:[] if item=='' else ([item] if isinstance(item,str) else list(item))
        entries.append({'reactants':sorted(unpack(reaction['reactant'])),
            'products':sorted(unpack(reaction['product'])),'rate_hex':float(reaction['rate']).hex()})
    # Sorting changes the report only; the input list/native source order stays.
    import json
    return sorted(entries,key=lambda entry:json.dumps(entry,sort_keys=True))


def select_functions(source,expected_sha256,names,namespace):
    if not isinstance(source,bytes) or hashlib.sha256(source).hexdigest()!=expected_sha256:
        raise ValueError('Exact source bytes required before AST compilation')
    tree=ast.parse(source);selected=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            if node.decorator_list or node.name in {other.name for other in selected}:raise ValueError('Duplicate/decorated selected source definition')
            if node.returns is not None or any(arg.annotation is not None for arg in node.args.args+node.args.posonlyargs+node.args.kwonlyargs):
                raise ValueError('Evaluated source annotations unsupported')
            for default in node.args.defaults+[value for value in node.args.kw_defaults if value is not None]:
                try:ast.literal_eval(default)
                except (ValueError,TypeError):raise ValueError('Only literal source defaults allowed before construction')
            selected.append(node)
        elif not isinstance(node,ast.FunctionDef):
            assigned={item.id for item in ast.walk(node) if isinstance(item,ast.Name) and isinstance(item.ctx,ast.Store)}
            imported={item.asname or item.name.split('.')[0] for item in ast.walk(node) if isinstance(item,ast.alias)}
            if (assigned|imported)&set(names):raise ValueError('Source selected function shadowed by top-level code')
    if {node.name for node in selected}!=set(names):raise ValueError('Every exact selected source function required')
    subset=ast.Module(body=selected,type_ignores=[]);bindings=dict(namespace)
    exec(compile(subset,'<pinned-isosplicer-dry-source>','exec'),bindings)
    return bindings,{'source_sha256':expected_sha256,'selected_function_names':[node.name for node in selected],
        'selected_AST_sha256':hashlib.sha256(ast.dump(subset,include_attributes=False).encode()).hexdigest(),
        'top_level_code_executed':0}
