"""Static SBML syntax/ownership inventory; no kinetic or model execution."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import libsbml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/home/ubuntu/.cache/vhcell-mtor-source-v1/pancreas_model_0_9_6_v1/pancreas_deepa.xml')
EXPECTED = '77abd13a4d776fc3fd27d6be17e02ebc1e7f2f489799209ed5c5874ac6009f52'
SHA = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert SHA(SOURCE) == EXPECTED
    document = libsbml.readSBMLFromFile(str(SOURCE))
    parse_messages = document.getNumErrors(); document.checkConsistency()
    model = document.getModel(); formula = libsbml.formulaToL3String
    assert (model.getNumSpecies(), model.getNumReactions(), model.getNumParameters(), model.getNumRules(),
            model.getNumEvents(), model.getNumInitialAssignments(), model.getNumFunctionDefinitions()) == (25,21,98,19,2,0,0)
    rules = {r.getVariable(): formula(r.getMath()) for r in model.getListOfRules()}
    def finite_or_literal(value): return value if math.isfinite(value) else str(value)
    species = []
    for s in model.getListOfSpecies():
        species.append({'id': s.getId(), 'compartment': s.getCompartment(),
            'declared_initial_concentration': finite_or_literal(s.getInitialConcentration()),
            'substance_units': s.getSubstanceUnits(), 'concentration_symbol': not s.getHasOnlySubstanceUnits(),
            'boundary': s.getBoundaryCondition(), 'constant': s.getConstant(),
            'owner': 'assignment rule' if s.getId() in rules else ('fixed reservoir' if s.getBoundaryCondition() else 'reaction ODE')})
    dynamic = [s['id'] for s in species if s['owner']=='reaction ODE']
    boundary = [s['id'] for s in species if s['boundary']]
    assert len(dynamic)==15 and len(boundary)==10
    stoichiometry = {}; selected = {}; atp_coefficients = {}; adenylate_coefficients = {}
    for r in model.getListOfReactions():
        net = Counter()
        for s in r.getListOfProducts(): net[s.getSpecies()] += s.getStoichiometry()
        for s in r.getListOfReactants(): net[s.getSpecies()] -= s.getStoichiometry()
        stoichiometry[r.getId()] = {k:v for k,v in net.items() if v}
        if net['atp']: atp_coefficients[r.getId()] = net['atp']
        if net['atp']+net['adp']: adenylate_coefficients[r.getId()] = net['atp']+net['adp']
        if r.getId() in ('ATPformation','ATPconsumption','ATP_ADP_CHANGE','IRS'):
            selected[r.getId()] = {'reversible':r.getReversible(),
                'reactants':[[s.getSpecies(),s.getStoichiometry()] for s in r.getListOfReactants()],
                'products':[[s.getSpecies(),s.getStoichiometry()] for s in r.getListOfProducts()],
                'symbolic_formula':formula(r.getKineticLaw().getMath())}
    assert adenylate_coefficients=={'ATP_ADP_CHANGE':1.0}
    events = []
    for e in model.getListOfEvents():
        trigger=e.getTrigger()
        events.append({'id':e.getId(),'trigger':formula(trigger.getMath()),
            'initialValue':trigger.getInitialValue(),'persistent':trigger.getPersistent(),
            'useValuesFromTriggerTime':e.getUseValuesFromTriggerTime(),'delay':e.isSetDelay(),'priority':e.isSetPriority(),
            'assignments':{a.getVariable():formula(a.getMath()) for a in e.getListOfEventAssignments()}})
    parameters = {p.getId():p for p in model.getListOfParameters()}
    keys = ['presim_duration','presim_glc_ext','sim_glc_ext','NUCLEOTIDE_CHANGE_Vm','IRSss_Vm',
            'IRSss_Katp_ratio','IRSss_hillatp_ratio','IRSfp_Vm','IRSfp_Kdatp_dt','datp_dt','IRS_ss','IRS_fp','IRS_per_vol']
    selected_parameters = {k:{'declared_value':finite_or_literal(parameters[k].getValue()),
        'units':parameters[k].getUnits(),'constant':parameters[k].getConstant()} for k in keys}
    def symbols(node):
        if node is None: return set()
        found = {node.getName()} if node.isName() else set()
        for i in range(node.getNumChildren()): found |= symbols(node.getChild(i))
        return found
    all_math = [r.getMath() for r in model.getListOfRules()] + [r.getKineticLaw().getMath() for r in model.getListOfReactions()]
    all_math += [e.getTrigger().getMath() for e in model.getListOfEvents()]
    refs=set().union(*(symbols(node) for node in all_math))
    tree=ET.fromstring(SOURCE.read_bytes());local=lambda e:e.tag.rsplit('}',1)[-1]
    notes = [e for e in tree.iter() if local(e)=='notes']
    note_text=' '.join(' '.join(''.join(n.itertext()).split()) for n in notes)
    license_paragraphs=[' '.join(''.join(e.itertext()).split()) for n in notes for e in n.iter()
                        if local(e)=='p' and ('license' in ''.join(e.itertext()).lower() or 'creative commons' in ''.join(e.itertext()).lower())]
    errors=[document.getError(i) for i in range(document.getNumErrors())]
    result={'schema':'vhcell.pancreas_static_readiness.v1','source_sha256':EXPECTED,
        'source_bytes':SOURCE.stat().st_size,'producer_sha256':SHA(Path(__file__)),
        'input_sha256':{n:SHA(ROOT/n) for n in ['results/pancreas_source_acquisition_v1.json',
            'results/pancreas_source_acquisition_completed_v1.json','results/resource_budget_phase_v7.json']},
        'parser':'libSBML '+libsbml.getLibSBMLDottedVersion()+' static parse/consistency only',
        'parse_messages':parse_messages,'consistency_messages':len(errors),
        'message_counts':dict(Counter(e.getSeverityAsString() for e in errors)),
        'model':{'id':model.getId(),'substance':model.getSubstanceUnits(),'time':model.getTimeUnits(),
                 'volume':model.getVolumeUnits(),'extent':model.getExtentUnits()},
        'units':{u.getId():[{'kind':libsbml.UnitKind_toString(x.getKind()),'exponent':x.getExponent(),
                           'scale':x.getScale(),'multiplier':x.getMultiplier()} for x in u.getListOfUnits()]
                 for u in model.getListOfUnitDefinitions()},
        'compartments':{c.getId():{'declared_size':finite_or_literal(c.getSize()),'units':c.getUnits(),
            'spatial_dimensions':c.getSpatialDimensions(),'constant':c.getConstant(),'assignment':rules.get(c.getId()),
            'species_in_compartment':[s['id'] for s in species if s['compartment']==c.getId()],
            'referenced_in_math':c.getId() in refs} for c in model.getListOfCompartments()},
        'species':species,'dynamic_species':dynamic,'boundary_species':boundary,
        'counts':{'species':25,'reactions':21,'global_parameters':98,'assignment_rules':len(rules),
                  'rate_rules':sum(r.isRate() for r in model.getListOfRules()),'events':2,
                  'initial_assignments':0,'function_definitions':0,
                  'local_parameters':sum(r.getKineticLaw().getNumLocalParameters() for r in model.getListOfReactions())},
        'assignment_formulas':rules,'selected_parameters':selected_parameters,'events':events,
        'reaction_stoichiometry':stoichiometry,'selected_reactions':selected,
        'ATP_extent_sum_coefficients':atp_coefficients,'ATP_plus_ADP_extent_sum_coefficients':adenylate_coefficients,
        'datp_dt_interpretation':'ATP amount-rate extent sum pmole/min, not divided bycyto; do not silently replace with concentration derivative',
        'IRS_interpretation':'computed reaction extent pmole/min; ins_ext/cpep_ext are constant boundary species, not accumulating secreted pools',
        'IRS_per_vol_interpretation':'IRS/cell, not IRS/cyto',
        'NaN_reference_boundary':'mm/pm areas declaredNaN, no species/math dependencies; assigned ext/cyto/mito values resolved by source rules, no areas invented',
        'comp_package_elements':[local(e) for e in tree.iter() if 'comp/version' in e.tag],
        'license_paragraphs':license_paragraphs,'full_notes_sha256':hashlib.sha256(note_text.encode()).hexdigest(),
        'scientific_scope':'mixed-context glycolysis/open ATP-ADP+buffered redox/phosphate and empirical secretion, no Ca/electrical/granule model',
        'numerical_engine_risk':'native comp-required attribute but no comp elements; inactiveNaN areas and event-t0 semantics require explicit engine conformance, no repair',
        'numerical_reference_candidate':'literal source default presim3mM/60min ->sim3mM; stimulus alternative requires explicit future registered input controls',
        'no_model_rate_solver_or_network_calls':True,'source_export_or_repair':False}
    assert SHA(SOURCE)==EXPECTED
    body=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n').encode();assert len(body)<23500
    out=ROOT/'results/pancreas_static_readiness_v1.json'
    fd=os.open(out,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'wb') as stream:stream.write(body)
    print(json.dumps({'result':str(out),'bytes':len(body),'sha256':SHA(out),'dynamic':dynamic,'source_calls':0}))


if __name__=='__main__': main()
