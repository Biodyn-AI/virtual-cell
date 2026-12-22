#!/usr/bin/env python3
"""Offline metadata audit of native ERK transfer events; no model execution."""

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import libsbml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
SOURCE_SHA = 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c'
CORE = ['vP33', 'vP34', 'vP35', 'vP36', 'vP37', 'vP38', 'vP39', 'vP40', 'vP41',
    'vP64', 'vP65', 'vP66', 'vP67', 'vP68', 'vP69', 'vP74', 'vP75',
    'vP76', 'vP77', 'vP78', 'vP79', 'vP175', 'vP176', 'vP177']
# A formal ERK activation-site ledger, not a chemical formula assignment.
# MEK and other bound proteins' phosphates are deliberately outside this ledger.
PHOSPHATES = {'ERK': 0, 'ERKnuc': 0, 'pERK': 1, 'ppERK': 2, 'ppERKnuc': 2,
    'ERK_ppMEK': 0, 'pERK_ppMEK': 1, 'pERK_MKP3': 1, 'ppERK_MKP3': 2,
    'ppERKnuc_MKP1': 2, 'ppERKnuc_pMKP1': 2, 'ppERK_BIM': 2, 'ppERK_BAD': 2,
    'E1_ppERK': 2, 'E2_ppERK': 2, 'E4_ppERK': 2, 'G2_SOS_ppERK': 2,
    'CRaf_ppERK': 2, 'NF1_ppERK': 2, 'RSK_ppERK': 2, 'cFos_ppERKnuc': 2, 'TSC2_ppERK': 2}


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def symbols(node):
    found = {node.getName()} if node is not None and node.isName() else set()
    if node is not None:
        for index in range(node.getNumChildren()): found.update(symbols(node.getChild(index)))
    return found


def sides(reaction):
    return [{item.getSpecies(): item.getStoichiometry() for item in group}
        for group in [reaction.getListOfReactants(), reaction.getListOfProducts()]]


def main():
    if Path.cwd().resolve() != ROOT: raise ValueError('Run from the project root')
    inputs = [SOURCE, 'data/sparced/input_files/Species.txt', 'data/sparced/input_files/Ratelaws.txt',
        'data/sparced/input_files/StoicMat.txt', 'artifacts/metabolism/human2.xml',
        'scripts/audit_erk_energy_boundary.py', 'requirements.lock.txt']
    frozen = {path: digest(ROOT/path) for path in inputs}
    if frozen[SOURCE] != SOURCE_SHA: raise ValueError('Pinned native source differs')
    document = libsbml.readSBMLFromFile(str(ROOT/SOURCE)); model = document.getModel()
    if model is None or any(document.getError(index).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
            for index in range(document.getNumErrors())): raise ValueError('Unreadable source SBML')
    if any([model.getNumRules(), model.getNumEvents(), model.getNumInitialAssignments(), model.getNumFunctionDefinitions()]):
        raise ValueError('Hidden writes/dependencies require a separate audit')
    erk_ids = {item.getId() for item in model.getListOfSpecies() if 'ERK' in item.getId()}
    if erk_ids != set(PHOSPHATES): raise ValueError('The explicit source ERK-state inventory changed')
    annotated = {item.getId() for item in model.getListOfSpecies()
        if {'MAPK1', 'MAPK3'}.intersection(re.findall(r'[A-Za-z][A-Za-z0-9]*', item.getAnnotationString()))}
    nonprotein = {prefix+gene for prefix in ['m_', 'ag_', 'ig_'] for gene in ['MAPK1', 'MAPK3']}
    if annotated-nonprotein != erk_ids: raise ValueError('Gene-annotation coverage reveals an unaccounted ERK protein state')
    species = {name: {'compartment': model.getSpecies(name).getCompartment(),
        'initial_concentration': model.getSpecies(name).getInitialConcentration(),
        'annotation_xml': model.getSpecies(name).getAnnotationString(),
        'has_only_substance_units': model.getSpecies(name).getHasOnlySubstanceUnits(),
        'activation_phosphate_ledger_weight': PHOSPHATES[name]} for name in sorted(erk_ids)}
    reactions = []
    for reaction in model.getListOfReactions():
        reactants, products = sides(reaction)
        if not erk_ids.intersection(set(reactants) | set(products)): continue
        stoichiometry = {key: products.get(key, 0)-reactants.get(key, 0) for key in set(reactants) | set(products)}
        law = reaction.getKineticLaw(); names = symbols(law.getMath())
        parameters = {name: {'value': model.getParameter(name).getValue(),
            'declared_units': model.getParameter(name).getUnits(), 'constant': model.getParameter(name).getConstant()}
            for name in sorted(names) if model.getParameter(name) is not None}
        reactions.append({'id': reaction.getId(), 'reactants': reactants, 'products': products,
            'modifiers': [item.getSpecies() for item in reaction.getListOfModifiers()],
            'reversible_SBML_flag': reaction.getReversible(),
            'kinetic_law': libsbml.formulaToL3String(law.getMath()), 'parameters': parameters,
            'local_parameter_count': law.getNumLocalParameters()+law.getNumParameters(),
            'ERK_moiety_delta': sum(value for key, value in stoichiometry.items() if key in erk_ids),
            'ERK_activation_phosphate_ledger_delta': sum(value*PHOSPHATES.get(key, 0) for key, value in stoichiometry.items()),
            'ERK_moiety_delta_by_compartment': {compartment: sum(value for key, value in stoichiometry.items()
                if key in erk_ids and model.getSpecies(key).getCompartment() == compartment) for compartment in ['Cytoplasm', 'Nucleus']},
            'ERK_activation_phosphate_delta_by_compartment': {compartment: sum(value*PHOSPHATES.get(key, 0)
                for key, value in stoichiometry.items() if model.getSpecies(key).getCompartment() == compartment)
                for compartment in ['Cytoplasm', 'Nucleus']}})
    by_id = {record['id']: record for record in reactions}
    births = [record for record in reactions if record['ERK_moiety_delta'] > 0]
    sinks = [record for record in reactions if record['ERK_moiety_delta'] < 0]
    if ({record['id'] for record in births} != {'vTL116', 'vTL117'}
            or any(record['reactants'] or record['ERK_activation_phosphate_ledger_delta'] for record in births)
            or any(record['products'] or record['ERK_moiety_delta'] != -1 for record in sinks)):
        raise ValueError('ERK birth/sink bookkeeping differs from the source inventory')
    expected_transfers = {
        'vP35': ({'ERK_ppMEK': 1.}, {'pERK': 1., 'ppMEK': 1.}, 'k1671 * ERK_ppMEK * Cytoplasm'),
        'vP38': ({'pERK_ppMEK': 1.}, {'ppERK': 1., 'ppMEK': 1.}, 'k1674 * pERK_ppMEK * Cytoplasm')}
    for identifier, (reactants, products, law) in expected_transfers.items():
        record = by_id[identifier]
        if (record['reactants'] != reactants or record['products'] != products or record['kinetic_law'] != law
                or record['ERK_moiety_delta'] != 0 or record['ERK_activation_phosphate_ledger_delta'] != 1
                or record['local_parameter_count'] or any(model.getSpecies(key).getCompartment() != 'Cytoplasm'
                    for key in set(reactants) | set(products))):
            raise ValueError('A clean cytoplasmic single-transfer event changed')
    # Independently compare generated SBML against the pinned upstream matrix.
    with (ROOT/'data/sparced/input_files/StoicMat.txt').open() as handle:
        reader = csv.reader(handle, delimiter='\t'); header = next(reader)
        columns = {key: header.index(key) for key in CORE}; raw = {key: {} for key in CORE}
        for row in reader:
            for key, column in columns.items():
                value = float(row[column])
                if value: raw[key][row[0]] = value
    for key in CORE:
        record = by_id[key]
        expected = {name: -value for name, value in record['reactants'].items()}
        for name, value in record['products'].items(): expected[name] = expected.get(name, 0)+value
        if raw[key] != {name: value for name, value in expected.items() if value}:
            raise ValueError('Raw matrix and generated SBML disagree: '+key)
    with (ROOT/'data/sparced/input_files/Species.txt').open() as handle:
        raw_species = [row for row in csv.DictReader(handle, delimiter='\t') if row['species'] in erk_ids]
    with (ROOT/'data/sparced/input_files/Ratelaws.txt').open() as handle:
        raw_laws = [row for row in csv.DictReader(handle, delimiter='\t') if row['Rxn_name'] in CORE]
    dormant = model.getSpecies('ppERK_MKP3')
    incident = [record for record in reactions if 'ppERK_MKP3' in set(record['reactants']) | set(record['products'])]
    if (dormant.getInitialConcentration() != 0 or any('ppERK_MKP3' in record['products'] for record in incident)
            or {record['id'] for record in incident} != {'vP68', 'vP69', 'vPd77'}
            or model.getParameter('k1711').getValue() != 0 or not model.getParameter('k1711').getConstant()):
        raise ValueError('The source dormant-state/zero-rate qualifiers changed')
    free_currencies = [item.getId() for item in model.getListOfSpecies()
        if item.getId().casefold() in {'atp', 'adp', 'pi', 'phosphate', 'h2o', 'amp'}
        or item.getName().casefold() in {'atp', 'adp', 'pi', 'phosphate', 'h2o', 'amp'}]
    human2 = []
    for _, element in ET.iterparse(ROOT/'artifacts/metabolism/human2.xml', events=('end',)):
        if (element.tag.endswith('}species') and element.attrib.get('compartment') == 'c'
                and element.attrib.get('name', '').casefold() in {'atp', 'adp', 'pi', 'h2o', 'h+'}):
            human2.append(dict(element.attrib))
        element.clear()
    if free_currencies or len(human2) != 5: raise ValueError('Currency-ownership inventory differs')
    result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'passed_source_metadata_checks': True,
        'input_sha256': frozen, 'SPARCED_commit': 'c6aacb7ee7c961e1b6b21853c3360e844cc7b13d',
        'source_erk_species': species, 'all_ERK_incident_reactions': reactions,
        'complete_formal_inventory': {
            'annotation_coverage': 'All native MAPK1/MAPK3-annotated protein states are covered; their gene/mRNA/promoter states are excluded explicitly.',
            'excluded_nonprotein_annotation_states': sorted(annotated.intersection(nonprotein)),
            'ERK_moieties_per_each_included_species': 1,
            'annotation_interpretation': 'MAPK1/MAPK3 are lumped alternative identities, not two ERK molecules per species. Weights are source-state activation-site counts, not whole-protein formulas.',
            'amount_basis': 'Native actual-compartment mol-equivalents: N=1e-9*sum(c_i*V_i); P_ERK=1e-9*sum(w_i*c_i*V_i), with c in nM and V in litre.',
            'exact_source_ledger_identity': 'dP_ERK/dt=1e-9*sum_j(delta_P_ERK[j]*J_native[j]); dN/dt has analogous moiety deltas. No trajectory or kinase rate is changed.',
            'birth_reactions': [record['id'] for record in births],
            'death_or_sink_reactions': [record['id'] for record in sinks],
            'nonzero_phosphate_deltas': {record['id']: record['ERK_activation_phosphate_ledger_delta']
                for record in reactions if record['ERK_activation_phosphate_ledger_delta']},
            'initial_native_ERK_mol_equivalent': 1e-9*sum(model.getSpecies(key).getInitialConcentration()*model.getCompartment(model.getSpecies(key).getCompartment()).getSize() for key in erk_ids),
            'initial_native_activation_phosphate_mol_equivalent': 1e-9*sum(PHOSPHATES[key]*model.getSpecies(key).getInitialConcentration()*model.getCompartment(model.getSpecies(key).getCompartment()).getSize() for key in erk_ids)},
        'raw_source_species_rows': raw_species, 'raw_core_ratelaw_rows': raw_laws,
        'raw_matrix_vs_generated_SBML_exact_comparisons': CORE,
        'units': {'model_substance': model.getSubstanceUnits(),
            'substance_definition': libsbml.UnitDefinition.printUnits(model.getUnitDefinition(model.getSubstanceUnits())),
            'model_time': model.getTimeUnits(), 'model_volume': model.getVolumeUnits(),
            'Cytoplasm_litre': model.getCompartment('Cytoplasm').getSize(),
            'Nucleus_litre': model.getCompartment('Nucleus').getSize(),
            'event_amount_conversion': 'Native reaction extent in nmol/s multiplied by1e-9 gives mol/s. Cytoplasmic selected substrates/products share the same actual volume; no extra volume or Avogadro factor.',
            'formal_dimensional_validation_claimed': False},
        'clean_event_count_boundary': {'reactions': ['vP35', 'vP38'], 'ATP_to_ADP_per_forward_event': 1,
            'ATP_demand_rate_mol_s': '1e-9*(J_vP35+J_vP38)',
            'scope': 'Stoichiometric phosphotransfer count for the two explicit cytoplasmic catalytic events. Binding/dissociation, transport, ERK abundance changes and other ERK substrate phosphorylations are not included.'},
        'free_signaling_currencies': free_currencies, 'native_Human2_cytoplasmic_currencies': human2,
        'qualifiers': {'no_native_ATP_ADP_Pi_state_or_kinetic_dependence': True,
            'ATPase_proxy_is_not_exact_phosphotransfer': 'A kinase retains phosphate on protein; freePi comes from dephosphorylation. ATP+water→ADP+Pi+H is an ATPase cost proxy unless bound-phosphate ownership and stock change are represented.',
            'dormant_nuclear_double_jump': 'vP75:ERKnuc→ppERKnuc, k1711=0; source preserved, never activated or repaired.',
            'nuclear_lumped_two_phosphate_losses': ['vP41', 'vP78', 'vP177'],
            'parallel_MKP3_independent_cyto_dephosphorylation': ['vP67', 'vP175', 'vP176'],
            'unformed_zero_initial_ppERK_MKP3': incident,
            'compartment_mismatch_to_resolve_before_nuclear_extension': 'ppERKnuc_pMKP1 is declaredCytoplasm; vP76/77/78 useNucleus rate-volume correction.',
            'gene_and_site_resolution': 'ERK combines MAPK1/MAPK3 and pERK does not specify pThr versus pTyr. No isoform/site-specific kinetic assignment.',
            'phosphate_ledger_limits': 'Weights track ERK activation phosphates only. Degradation removes bound phosphate without a recycling credit; unchanged ERK phosphate weight does not mean other substrates incur no ATP cost.'},
        'primary_chemistry_sources': [
            {'url': 'https://iubmb.qmul.ac.uk/enzyme/EC2/7/12/2.html', 'fact': 'MAPKK is a dual-specific ATP:protein phosphotransferase producingADP.'},
            {'url': 'https://enzyme.expasy.org/EC/2.7.12.2', 'fact': 'Per-site Ser/Thr/Tyr phosphotransfer uses1ATP and yields1ADP, with protein-bound phosphate.'},
            {'url': 'https://enzyme.expasy.org/EC/3.1.3.16', 'fact': 'ProteinSer/Thr dephosphorylation hydrolyses the bond and releasesphosphate.'},
            {'url': 'https://enzyme.expasy.org/EC/3.1.3.48', 'fact': 'ProteinTyr dephosphorylation releasesphosphate; no ATP regeneration.'}],
        'future_gate': 'A separately registered extent observer can count these source events without replacing their rates. A complete atom/charge-balanced interface needs an explicit bound-phosphate convention and grossdephosphorylation/degradation bookkeeping. ATP kinetics/feedback require independent parameters and validation.',
        'source_files_changed': False, 'new_engine_instances': 0, 'new_integrations': 0, 'new_optimizations': 0,
        'energy_feedback_implemented': False, 'held_out_or_experimental_validation': False}
    if any(digest(ROOT/path) != checksum for path, checksum in frozen.items()): raise ValueError('An input changed during audit')
    path = ROOT/'results/erk_energy_boundary_audit_v1.json'
    payload = json.dumps(result, indent=2, allow_nan=False)+'\n'
    if len(payload.encode()) > 256*1024: raise ValueError('Compact audit budget exceeded')
    with path.open('x') as handle: handle.write(payload)
    print(json.dumps({'passed': True, 'receipt': str(path), 'sha256': digest(path), 'bytes': path.stat().st_size,
        'ERK_species': len(species), 'incident_reactions': len(reactions), 'new_LP_or_ODE_runs': 0}))


if __name__ == '__main__': main()
