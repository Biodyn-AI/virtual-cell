"""Small synthetic static sources; no actual SBML audit, rates or solver calls."""
import xml.etree.ElementTree as ET

import pytest

from vhcell.source_invariants import analyze_source


def fixture():
    model = ET.Element('model', timeUnits='second', volumeUnits='litre')
    compartments = ET.SubElement(model, 'listOfCompartments')
    ET.SubElement(compartments, 'compartment', id='Cytoplasm', size='2', units='litre', constant='true')
    species = ET.SubElement(model, 'listOfSpecies')
    for name in ['TF', 'EIF4E']:
        ET.SubElement(species, 'species', id=name, compartment='Cytoplasm', initialConcentration='1',
            hasOnlySubstanceUnits='false', boundaryCondition='false', constant='false')
    parameters = ET.SubElement(model, 'listOfParameters')
    reactions = ET.SubElement(model, 'listOfReactions')
    genes = ['A', 'B', 'C']
    def reaction(name, reactants, products, expression):
        node = ET.SubElement(reactions, 'reaction', id=name, reversible='false')
        for field, ids in [('listOfReactants', reactants), ('listOfProducts', products)]:
            if ids:
                refs = ET.SubElement(node, field)
                for identifier in ids:
                    ET.SubElement(refs, 'speciesReference', species=identifier, stoichiometry='1', constant='true')
        law = ET.SubElement(node, 'kineticLaw')
        law.append(ET.fromstring('<math>'+expression+'</math>'))
    for i, gene in enumerate(genes, 1):
        a, inactive, rna = 'ag_'+gene, 'ig_'+gene, 'm_'+gene
        for name, initial in [(a, '.1' if i < 3 else '0'), (inactive, '1' if i < 3 else '0'),
                (rna, '1' if i == 1 else '0'), ('p_'+gene, '1')]:
            ET.SubElement(species, 'species', id=name, compartment='Cytoplasm', initialConcentration=initial,
                hasOnlySubstanceUnits='false', boundaryCondition='false', constant='false')
        values = {'on'+str(i): '.0005', 'off'+str(i): '.005', 'leak'+str(i): '.1' if i == 1 else '0',
            'max'+str(i): '.2' if i == 1 else '0', 'decay'+str(i): '.00002' if i < 3 else '0',
            'translation'+str(i): '.01', 'Km'+str(i): '100'}
        for name, value in values.items():
            ET.SubElement(parameters, 'parameter', id=name, value=value, constant='true')
        reaction('vGac'+str(i), [inactive], [a], '<apply><times/><ci>on'+str(i)+'</ci><ci>'+inactive+'</ci></apply>')
        reaction('vGin'+str(i), [a], [inactive], '<apply><times/><ci>off'+str(i)+'</ci><ci>'+a+'</ci></apply>')
        reaction('vTC'+str(i), [], [rna], '<apply><times/><apply><plus/><apply><times/><ci>leak'+str(i)+'</ci><ci>'+a+'</ci></apply><apply><times/><ci>max'+str(i)+'</ci><ci>'+a+'</ci><ci>TF</ci></apply></apply><ci>Cytoplasm</ci></apply>')
        reaction('vTCd'+str(i), [rna], [], '<apply><times/><ci>decay'+str(i)+'</ci><ci>'+rna+'</ci><ci>Cytoplasm</ci></apply>')
        reaction('vTL'+str(i), [], ['p_'+gene], '<apply><times/><ci>translation'+str(i)+'</ci><ci>'+rna+'</ci><apply><divide/><ci>EIF4E</ci><apply><plus/><ci>Km'+str(i)+'</ci><ci>EIF4E</ci></apply></apply><ci>Cytoplasm</ci></apply>')
    root = ET.Element('sbml'); root.append(model)
    return root, genes


def analyze(root, genes):
    return analyze_source(ET.tostring(root), genes)


def find(root, kind, identifier):
    return next(node for node in root.iter(kind) if node.get('id') == identifier)


def test_exact_stationary_pairs_and_degenerate_zero_decay():
    root, genes = fixture(); report = analyze(root, genes)
    assert report['passed'] is True
    assert report['counts']['stationary_promoter_pairs'] == 3
    assert report['counts']['nonzero_balanced_gross_flow_pairs'] == 2
    assert report['counts']['zero_RNA_invariants'] == 2
    assert report['counts']['zero_birth_columns'] == 4
    assert report['gross_transfer_fluxes_set_to_zero'] is False
    assert report['binary64_path_equivalence_claimed'] is False
    assert [row[1] for row in report['zero_RNA_rows']] == ['B', 'C']
    assert report['zero_RNA_rows'][-1][3] == '0'


@pytest.mark.parametrize('change', ['initial', 'coefficient', 'nonconstant', 'extra_writer', 'extra_reader'])
def test_changed_promoter_balance_or_ownership_rejected(change):
    root, genes = fixture()
    if change == 'initial':
        find(root, 'species', 'ag_A').set('initialConcentration', '.11')
    elif change == 'coefficient':
        find(root, 'parameter', 'on1').set('value', '.0006')
    elif change == 'nonconstant':
        find(root, 'parameter', 'off1').set('constant', 'false')
    elif change == 'extra_writer':
        reaction = find(root, 'reaction', 'vTC1')
        ET.SubElement(reaction.find('listOfProducts'), 'speciesReference', species='ag_A', stoichiometry='1', constant='true')
    else:
        for node in find(root, 'reaction', 'vTC2').iter('ci'):
            if node.text == 'ag_B':
                node.text = 'ag_A'
    with pytest.raises(ValueError):
        analyze(root, genes)


@pytest.mark.parametrize('change', ['rule', 'event', 'initial_assignment', 'function', 'local_shadow',
    'zero_volume', 'changing_volume', 'negative_initial', 'model_conversion', 'species_conversion'])
def test_hidden_writes_or_invalid_domains_rejected(change):
    root, genes = fixture(); model = root.find('model')
    structures = {'rule': ('listOfRules', 'assignmentRule'), 'event': ('listOfEvents', 'event'),
        'initial_assignment': ('listOfInitialAssignments', 'initialAssignment'),
        'function': ('listOfFunctionDefinitions', 'functionDefinition')}
    if change in structures:
        collection, entry = structures[change]; ET.SubElement(ET.SubElement(model, collection), entry)
    elif change == 'local_shadow':
        law = find(root, 'reaction', 'vGac1').find('kineticLaw')
        ET.SubElement(ET.SubElement(law, 'listOfLocalParameters'), 'localParameter', id='on1', value='.1')
    elif change == 'zero_volume':
        find(root, 'compartment', 'Cytoplasm').set('size', '0')
    elif change == 'changing_volume':
        find(root, 'compartment', 'Cytoplasm').set('constant', 'false')
    elif change == 'negative_initial':
        find(root, 'species', 'ig_A').set('initialConcentration', '-1')
    elif change == 'model_conversion':
        model.set('conversionFactor', 'factor')
    else:
        find(root, 'species', 'ag_A').set('conversionFactor', 'factor')
    with pytest.raises(ValueError):
        analyze(root, genes)


def test_zero_initial_without_zero_TC_is_not_a_zero_invariant():
    root, genes = fixture(); find(root, 'parameter', 'leak2').set('value', '.001')
    report = analyze(root, genes)
    assert [row[1] for row in report['zero_RNA_rows']] == ['C']
    assert report['zero_initial_RNA_obstructions'] == [[2, 'B', 'transcription_not_identically_zero']]


def test_positive_initial_RNA_is_never_assigned_zero():
    root, genes = fixture(); find(root, 'species', 'm_B').set('initialConcentration', '.01')
    assert [row[1] for row in analyze(root, genes)['zero_RNA_rows']] == ['C']


def test_extra_RNA_writer_and_nonlinear_decay_rejected():
    for mode in ('writer', 'decay'):
        root, genes = fixture()
        if mode == 'writer':
            product = find(root, 'reaction', 'vTL2').find('listOfProducts')
            ET.SubElement(product, 'speciesReference', species='m_B', stoichiometry='1', constant='true')
        else:
            node = find(root, 'reaction', 'vTCd2').find('kineticLaw/math/apply')
            ET.SubElement(node, 'ci').text = 'm_B'
        with pytest.raises(ValueError):
            analyze(root, genes)


def test_zero_RNA_does_not_imply_constitutive_translation_is_zero():
    root, genes = fixture()
    for node in find(root, 'reaction', 'vTL2').iter('ci'):
        if node.text == 'm_B':
            node.text = 'TF'
    report = analyze(root, genes)
    assert report['counts']['zero_RNA_invariants'] == 2
    assert report['counts']['zero_birth_columns'] == 3
    assert report['zero_RNA_rows'][0][-1] is False


def test_unknown_symbol_and_gene_order_mismatch_rejected():
    root, genes = fixture()
    for node in find(root, 'reaction', 'vTC1').iter('ci'):
        if node.text == 'TF':
            node.text = 'undeclared'
    with pytest.raises(ValueError):
        analyze(root, genes)
    root, genes = fixture()
    with pytest.raises(ValueError):
        analyze(root, genes[::-1])


@pytest.mark.parametrize('mode', ['fixed_zero_denominator', 'zero_RNA_denominator'])
def test_zero_factor_never_hides_a_provably_undefined_expression(mode):
    root, genes = fixture()
    law = find(root, 'reaction', 'vTL2').find('kineticLaw/math/apply')
    division = next(node for node in law.iter('apply') if node[0].tag == 'divide')
    division.remove(division[2])
    denominator = ET.SubElement(division, 'cn' if mode == 'fixed_zero_denominator' else 'ci')
    denominator.text = '0' if mode == 'fixed_zero_denominator' else 'm_B'
    with pytest.raises(ValueError):
        analyze(root, genes)
