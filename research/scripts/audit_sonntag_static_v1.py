"""Read authenticated SBML declarations and formulas; never evaluate kinetics."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import libsbml


ROOT = Path(__file__).resolve().parents[1]
CACHE = Path('/home/ubuntu/.cache/vhcell-mtor-source-v1')
PINS = {'BIOMD0000000580_url.xml': 'ea8644c74f15bc5f0898d65c0d1bef000b38b2e38f28f8e732aeeadc8eeaf79a',
        'curation_notes.txt': '843cd5eaa53a56534bf14455e1802026b62a791c26ba522dc83561a0f986a45a'}
SHA = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    for name, expected in PINS.items():
        assert SHA(CACHE / name) == expected, name
    document = libsbml.readSBMLFromFile(str(CACHE / 'BIOMD0000000580_url.xml'))
    parse_count = document.getNumErrors()
    document.checkConsistency()  # Static SBML checks; no model export or repair.
    model = document.getModel()
    formula = libsbml.formulaToL3String
    annotation_links = lambda item: [item.getCVTerm(i).getResourceURI(j)
        for i in range(item.getNumCVTerms()) for j in range(item.getCVTerm(i).getNumResources())]
    species = [{'id': s.getId(), 'initial_concentration': s.getInitialConcentration(),
                'boundary': s.getBoundaryCondition(), 'constant': s.getConstant(),
                'has_only_substance_units': s.getHasOnlySubstanceUnits(),
                'compartment': s.getCompartment(), 'explicit_units': s.getSubstanceUnits(),
                'annotations': annotation_links(s)} for s in model.getListOfSpecies()]
    assert all(math.isfinite(s['initial_concentration']) for s in species)
    globals_ = [{'id': p.getId(), 'value': p.getValue(), 'units': p.getUnits(),
                 'constant': p.getConstant()} for p in model.getListOfParameters()]
    units = {u.getId(): [{'kind': libsbml.UnitKind_toString(v.getKind()),
                          'exponent': v.getExponent(), 'scale': v.getScale(),
                          'multiplier': v.getMultiplier()} for v in u.getListOfUnits()]
             for u in model.getListOfUnitDefinitions()}
    selected = {'reaction_' + str(i) for i in (7, 8, 13, 14, 18, 23, 24)}
    reactions = []
    for reaction in model.getListOfReactions():
        if reaction.getId() not in selected: continue
        law = reaction.getKineticLaw()
        reactions.append({'id': reaction.getId(), 'name': reaction.getName(),
            'reactants': [[s.getSpecies(), s.getStoichiometry()] for s in reaction.getListOfReactants()],
            'products': [[s.getSpecies(), s.getStoichiometry()] for s in reaction.getListOfProducts()],
            'modifiers_verbatim': [s.getSpecies() for s in reaction.getListOfModifiers()],
            'symbolic_formula_not_evaluated': formula(law.getMath())})
    errors = [document.getError(i) for i in range(document.getNumErrors())]
    ns = {'s': 'http://www.sbml.org/sbml/level2/version4'}
    xml = ET.fromstring((CACHE / 'BIOMD0000000580_url.xml').read_bytes())
    license_node = next(node for node in xml.iter() if node.attrib.get('class') == 'dc:license')
    result = {'schema': 'vhcell.sonntag_static_readiness.v1', 'libsbml_version': libsbml.getLibSBMLDottedVersion(),
        'source_sha256': PINS, 'producer_sha256': SHA(Path(__file__)),
        'resource_v6_sha256': SHA(ROOT / 'results/resource_budget_phase_v6.json'),
        'model_id': model.getId(), 'sbml_level_version': [document.getLevel(), document.getVersion()],
        'native_license': ' '.join(''.join(license_node.itertext()).split()),
        'model_annotation_links': annotation_links(model), 'unit_definitions': units,
        'compartments': [{'id': c.getId(), 'size': c.getSize(), 'constant': c.getConstant(),
                          'spatial_dimensions': c.getSpatialDimensions(), 'explicit_units': c.getUnits()}
                         for c in model.getListOfCompartments()],
        'species': species, 'global_parameters': globals_,
        'counts': {'species': model.getNumSpecies(), 'reactions': model.getNumReactions(),
                   'global_parameters': model.getNumParameters(),
                   'local_parameters_L2': sum(r.getKineticLaw().getNumParameters() for r in model.getListOfReactions()),
                   'function_definitions': model.getNumFunctionDefinitions(),
                   'assignment_rules': sum(r.isAssignment() for r in model.getListOfRules()),
                   'rate_rules': sum(r.isRate() for r in model.getListOfRules()),
                   'algebraic_rules': sum(r.isAlgebraic() for r in model.getListOfRules()),
                   'events': model.getNumEvents(), 'initial_assignments': model.getNumInitialAssignments(),
                   'constraints': model.getNumConstraints(),
                   'reversible_reactions': sum(r.getReversible() for r in model.getListOfReactions()),
                   'boundary_species': sum(s['boundary'] for s in species),
                   'negative_initials': sum(s['initial_concentration'] < 0 for s in species)},
        'assignment_formulas': {r.getVariable(): formula(r.getMath()) for r in model.getListOfRules()},
        'selected_source_reactions': reactions,
        'selected_function_bodies': {f.getId(): formula(f.getMath()) for f in model.getListOfFunctionDefinitions()
                                     if any(f.getId() in r['symbolic_formula_not_evaluated'] for r in reactions)},
        'missing_species_tokens': [token for token in ['EIF4EBP1', '4EBP', 'EIF4E', 'Raptor', 'RPTOR', 'ATP', 'ADP', 'AMP']
                                  if not any(s['id'].casefold() == token.casefold() for s in species)],
        'curation_note_verbatim': (CACHE / 'curation_notes.txt').read_text(),
        'curation_time_horizon': None, 'external_trace_or_parameter_set_payloads_opened': False,
        'static_consistency': {'parse_messages': parse_count, 'total_messages': len(errors),
            'by_severity': dict(Counter(e.getSeverityAsString() for e in errors)),
            'by_id': dict(Counter(str(e.getErrorId()) for e in errors)),
            'warning_examples': [{'id': e.getErrorId(), 'message': e.getMessage()} for e in errors[:2]]},
        'rate_derivative_or_model_calls': 0, 'network_calls': 0, 'exports_repairs_or_parameter_changes': 0,
        'prior_software_failure': {'reason': 'Pretty JSON exceeded24000B subcap; assertion before report write',
          'history': 'code_history/sonntag_static_pretty_report_failed_v1.zip',
          'history_sha256': SHA(ROOT / 'code_history/sonntag_static_pretty_report_failed_v1.zip'),
          'revision': 'lossless compact JSON serialization, no field or scientific change'}}
    for name, expected in PINS.items(): assert SHA(CACHE / name) == expected
    body = (json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n').encode()
    assert len(body) <= 24000
    output = ROOT / 'results/sonntag_static_readiness_v1.json'
    descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'wb') as stream: stream.write(body)
    print(json.dumps({'output': str(output), 'bytes': len(body), 'sha256': SHA(output), 'counts': result['counts']}))


if __name__ == '__main__': main()
