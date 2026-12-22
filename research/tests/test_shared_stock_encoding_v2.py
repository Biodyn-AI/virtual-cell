"""Manufactured source/ledger mutations; no actual source, records or models."""
from copy import deepcopy
import hashlib
import json
import xml.etree.ElementTree as ET

import pytest

from vhcell import shared_stock_encoding_v2 as shared


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def ledger_fixture():
    genes = {i: 'G'+str(i) for i in range(1, 142)}
    products = {i: 'P'+str(i) for i in range(1, 142)}
    for index, gene, product, _, _ in shared.OWNER_SPECS:
        genes[index], products[index] = gene, product
    for i, gene, product in [(85, 'KRAS', 'RasD'), (86, 'HRAS', 'RasD'), (128, 'FGFR2', 'Fr')]:
        genes[i], products[i] = gene, product
    rows = [[genes[i], f'ENSG{i:011d}', products[i] if i not in (27, 28, 29, 30) else None,
        0, 0, 0, 0 if i not in (27, 28, 29, 30) else None,
        0 if i not in (27, 28, 29, 30) else None, 1] for i in range(1, 142)]
    registry = {'columns': ['gene', 'input_RNA_ENSEMBL', 'protein', 'rna_compartment',
        'input_rna_compartment', 'TC_extent_compartment', 'protein_compartment', 'TL_extent_compartment', 'EIF4E_dependency'],
        'rows': rows, 'compartments': [{'id': 'Cytoplasm', 'size': '5.25e-12', 'units': 'litre', 'constant': 'true'},
            {'id': 'Nucleus', 'size': '1.75e-12', 'units': 'litre', 'constant': 'true'}],
        'preexisting_identity_review': {}, 'literal_annotation_disagreements': []}
    ledger = {'gene_entries': [], 'selected_summary_rows': [],
        'selected_fasta_records': {'refseq_rna.fna.gz': [], 'refseq_protein.faa.gz': []}}
    for index, gene, _, nm, np in shared.OWNER_SPECS:
        ledger['gene_entries'].append({'gene': gene, 'summary_candidates': [index],
            'status': 'MANE_reference_candidates_SPARCED_isoform_unresolved'})
        ledger['selected_summary_rows'].append({'summary_record_index': index, 'symbol': gene,
            'Ensembl_Gene': f'ENSG{index:011d}.1', '#NCBI_GeneID': 'GeneID:'+str(index),
            'RefSeq_nuc': nm, 'RefSeq_prot': np, 'Ensembl_nuc': f'ENST{index:011d}.1',
            'Ensembl_prot': f'ENSP{index:011d}.1', 'MANE_status': 'MANE Select'})
        rna = {'accession': nm, 'provider': 'RefSeq', 'kind': 'rna', 'rna_U_comparison_sha256': digest('ACGU'),
            'composition': {'length': 4, 'sha256_normalized': digest('ACGT'),
                'character_counts': dict.fromkeys('ACGT', 1), 'canonical_base_counts': dict.fromkeys('ACGT', 1)|{'U': 0},
                'ambiguous_character_counts': {}}}
        aa = {a: int(a in 'AM') for a in 'ACDEFGHIKLMNPQRSTVWY'}
        protein = {'accession': np, 'provider': 'RefSeq', 'kind': 'protein',
            'composition': {'length': 2, 'sha256_normalized': digest('MA'), 'character_counts': {'M': 1, 'A': 1},
                'standard_amino_acid_counts': aa, 'unknown_or_nonstandard_amino_acid_counts': {}, 'stop_character_count': 0}}
        ledger['selected_fasta_records']['refseq_rna.fna.gz'].append(rna)
        ledger['selected_fasta_records']['refseq_protein.faa.gz'].append(protein)
    return registry, ledger


def ci(name):
    node = ET.Element('ci'); node.text = name; return node


def apply(operator, *nodes):
    node = ET.Element('apply'); ET.SubElement(node, operator); node.extend(nodes); return node


def source_fixture(registry):
    model = ET.Element('model', {'timeUnits': 'second'})
    compartments = ET.SubElement(model, 'listOfCompartments')
    for c in registry['compartments']: ET.SubElement(compartments, 'compartment', c)
    species = ET.SubElement(model, 'listOfSpecies'); identifiers = {'EIF4E'}
    for row in registry['rows']:
        identifiers.update(['m_'+row[0], 'ag_'+row[0]])
        if row[2]: identifiers.add(row[2])
    for name in sorted(identifiers):
        ET.SubElement(species, 'species', {'id': name, 'compartment': 'Cytoplasm',
            'initialConcentration': '0', 'constant': 'false', 'boundaryCondition': 'false', 'hasOnlySubstanceUnits': 'false'})
    parameters = ET.SubElement(model, 'listOfParameters'); reactions = ET.SubElement(model, 'listOfReactions')
    for index, row in enumerate(registry['rows'], 1):
        gene, _, product = row[:3]
        for name, value in [('tc'+str(index), '.1'), ('kd'+str(index), '.02'), ('kt'+str(index), '.3'), ('km'+str(index), '100')]:
            ET.SubElement(parameters, 'parameter', {'id': name, 'value': value, 'constant': 'true'})
        def reaction(name, reactants, products, modifiers, expression):
            node = ET.SubElement(reactions, 'reaction', {'id': name, 'reversible': 'false'})
            for label, mapping in [('listOfReactants', reactants), ('listOfProducts', products)]:
                group = ET.SubElement(node, label)
                for symbol, count in mapping.items(): ET.SubElement(group, 'speciesReference', {'species': symbol, 'stoichiometry': str(count), 'constant': 'true'})
            mods = ET.SubElement(node, 'listOfModifiers')
            for symbol in modifiers: ET.SubElement(mods, 'modifierSpeciesReference', {'species': symbol})
            law = ET.SubElement(node, 'kineticLaw'); math = ET.SubElement(law, 'math'); math.append(expression)
        reaction('vTC'+str(index), {}, {'m_'+gene: 1}, ['ag_'+gene], apply('times', ci('tc'+str(index)), ci('ag_'+gene), ci('Cytoplasm')))
        reaction('vTCd'+str(index), {'m_'+gene: 1}, {}, [], apply('times', ci('kd'+str(index)), ci('m_'+gene), ci('Cytoplasm')))
        if product:
            law = apply('times', ci('kt'+str(index)), ci('m_'+gene),
                apply('divide', ci('EIF4E'), apply('plus', ci('km'+str(index)), ci('EIF4E'))), ci('Cytoplasm'))
            reaction('vTL'+str(index), {}, {product: 1}, ['m_'+gene, 'EIF4E'], law)
    sbml = ET.Element('sbml'); sbml.append(model)
    return sbml


def node(root, tag, identifier):
    return next(n for n in root.iter(tag) if n.get('id') == identifier)


def test_exact41_same_row_reference_candidates_are_event_specific_not_stock_costs():
    registry, ledger = ledger_fixture()
    owners = shared.select_shared_owners(registry, ledger)
    assert len(owners) == 41 and len({o['product'] for o in owners}) == 17
    assert [o['index'] for o in owners] == [s[0] for s in shared.OWNER_SPECS]
    assert all(o['reference_cell_isoform_assigned'] is False for o in owners)
    assert all(o['functional_stock_identity_validated'] is False for o in owners)
    assert 'classIII' in next(o for o in owners if o['gene'] == 'PIK3R4')['functional_role_caveat']
    assert 'classib' in next(o for o in owners if o['gene'] == 'PIK3CG')['functional_role_caveat'].lower()
    assert {o['gene'] for o in owners if o['index'] in shared.ZERO_RNA_INDICES} == {'BCL2', 'PIK3CG', 'PIK3CD', 'RASGRP1', 'PRKCG'}
    assert owners[0]['shared_writer_indices'] == [32, 33]
    assert next(o for o in owners if o['gene'] == 'NRAS')['shared_writer_indices'] == [84, 85, 86]
    assert next(o for o in owners if o['gene'] == 'FGFR1')['shared_writer_indices'] == [127, 128]


@pytest.mark.parametrize('mutation', ['multiple', 'wrong_pair', 'gene_core', 'quarantine', 'literal_conflict',
    'RNA_compartment', 'TC_compartment', 'product_compartment', 'TL_compartment', 'single_writer', 'bad_bases', 'unknown_AA',
    'RNA_length', 'AA_length', 'negative_counts', 'bad_hash', 'wrong_provider', 'wrong_kind'])
def test_selector_never_silently_repairs_or_drops_an_unqualified_owner(mutation):
    registry, ledger = ledger_fixture(); first = registry['rows'][31]
    if mutation == 'multiple': ledger['gene_entries'][0]['summary_candidates'].append(999)
    elif mutation == 'wrong_pair': ledger['selected_summary_rows'][0]['RefSeq_prot'] = shared.REFERENCE_PAIRS[1][2]
    elif mutation == 'gene_core': ledger['selected_summary_rows'][0]['Ensembl_Gene'] = 'ENSG99999999999.1'
    elif mutation == 'quarantine': registry['preexisting_identity_review']['TNFRSF10A'] = 'blocked'
    elif mutation == 'literal_conflict': registry['literal_annotation_disagreements'].append([32, 'TNFRSF10A', 'R', 'OTHER'])
    elif mutation.endswith('_compartment'):
        first[{'RNA_compartment': 3, 'TC_compartment': 5, 'product_compartment': 6, 'TL_compartment': 7}[mutation]] = 1
    elif mutation == 'single_writer': first[2] = 'unique_other_stock'
    elif mutation == 'bad_bases': ledger['selected_fasta_records']['refseq_rna.fna.gz'][0]['composition']['ambiguous_character_counts'] = {'N': 1}
    elif mutation == 'unknown_AA': ledger['selected_fasta_records']['refseq_protein.faa.gz'][0]['composition']['unknown_or_nonstandard_amino_acid_counts'] = {'X': 1}
    elif mutation == 'RNA_length': ledger['selected_fasta_records']['refseq_rna.fna.gz'][0]['composition']['length'] = 5
    elif mutation == 'AA_length': ledger['selected_fasta_records']['refseq_protein.faa.gz'][0]['composition']['length'] = 3
    elif mutation == 'negative_counts': ledger['selected_fasta_records']['refseq_protein.faa.gz'][0]['composition']['standard_amino_acid_counts']['A'] = -1
    elif mutation == 'bad_hash': ledger['selected_fasta_records']['refseq_rna.fna.gz'][0]['composition']['sha256_normalized'] = 'not SHA256'
    elif mutation == 'wrong_provider': ledger['selected_fasta_records']['refseq_rna.fna.gz'][0]['provider'] = 'Other'
    else: ledger['selected_fasta_records']['refseq_protein.faa.gz'][0]['kind'] = 'rna'
    with pytest.raises(ValueError): shared.select_shared_owners(registry, ledger)


def test_structural_shared_birth_proof_and_regular_TL_domain():
    registry, ledger = ledger_fixture(); owners = shared.select_shared_owners(registry, ledger)
    source = ET.tostring(source_fixture(registry))
    proof = shared.prove_shared_births(source, registry, owners)
    assert proof['passed'] is True and proof['shared_gene_owners'] == 41
    assert proof['shared_stocks'] == 17 and proof['source_rate_evaluations'] == 0
    assert proof['TC_TL_all_Cytoplasm'] is True
    assert proof['old40_selector_modified'] is False
    assert all(row['RNA_writers'] == ['vTC'+str(row['index']), 'vTCd'+str(row['index'])] for row in proof['owners'])
    assert all(row['TL_domain'] == 'mRNA>=0,EIF4E>=0; fixed positive Km' for row in proof['owners'])


@pytest.mark.parametrize('mutation', ['extra_RNA_writer', 'wrong_TC_product', 'TL_RNA_consumption', 'TL_stoich',
    'wrong_TL_product', 'missing_EIF4E', 'wrong_RNA', 'negative_Km', 'mutable_parameter', 'local_shadow',
    'rule', 'event', 'conversion', 'volume', 'wrong_shared_writer', 'mutable_TC_parameter'])
def test_source_structure_mutations_fail_instead_of_inventing_a_mapping(mutation):
    registry, ledger = ledger_fixture(); owners = shared.select_shared_owners(registry, ledger); source = source_fixture(registry)
    tl = node(source, 'reaction', 'vTL32')
    if mutation == 'extra_RNA_writer':
        extra = deepcopy(node(source, 'reaction', 'vTC32')); extra.set('id', 'extra_RNA_birth')
        source.find('model/listOfReactions').append(extra)
    elif mutation == 'wrong_TC_product': node(source, 'reaction', 'vTC32').find('listOfProducts/speciesReference').set('species', 'm_TNFRSF10B')
    elif mutation == 'TL_RNA_consumption': ET.SubElement(tl.find('listOfReactants'), 'speciesReference', {'species': 'm_TNFRSF10A', 'stoichiometry': '1', 'constant': 'true'})
    elif mutation == 'TL_stoich': tl.find('listOfProducts/speciesReference').set('stoichiometry', '2')
    elif mutation == 'wrong_TL_product': tl.find('listOfProducts/speciesReference').set('species', 'pC8')
    elif mutation in ('missing_EIF4E', 'wrong_RNA'):
        for item in tl.iter('ci'):
            if item.text == ('EIF4E' if mutation == 'missing_EIF4E' else 'm_TNFRSF10A'):
                item.text = 'm_TNFRSF10B'
    elif mutation == 'negative_Km': node(source, 'parameter', 'km32').set('value', '-100')
    elif mutation == 'mutable_parameter': node(source, 'parameter', 'kt32').set('constant', 'false')
    elif mutation == 'local_shadow': ET.SubElement(ET.SubElement(tl.find('kineticLaw'), 'listOfLocalParameters'), 'localParameter', {'id': 'EIF4E', 'value': '1'})
    elif mutation == 'rule': ET.SubElement(ET.SubElement(source.find('model'), 'listOfRules'), 'assignmentRule', {'variable': 'm_TNFRSF10A'})
    elif mutation == 'event': ET.SubElement(ET.SubElement(source.find('model'), 'listOfEvents'), 'event', {'id': 'event'})
    elif mutation == 'conversion': source.find('model').set('conversionFactor', 'conversion')
    elif mutation == 'volume': node(source, 'compartment', 'Cytoplasm').set('constant', 'false')
    elif mutation == 'wrong_shared_writer': node(source, 'reaction', 'vTL85').find('listOfProducts/speciesReference').set('species', 'MEK')
    else: node(source, 'parameter', 'tc32').set('constant', 'false')
    with pytest.raises(ValueError): shared.prove_shared_births(ET.tostring(source), registry, owners)


def test_existing80_event_dicts_order_and_hash_are_retained_without_looser_old_selection():
    registry, ledger = ledger_fixture(); owners = shared.select_shared_owners(registry, ledger)
    existing = [{'name': 'old'+str(i), 'reaction': 'oldreaction'+str(i), 'gene': 'oldgene'+str(i),
        'product': 'oldproduct'+str(i), 'extent_compartment': 'Cytoplasm', 'product_compartment': 'Cytoplasm'} for i in range(80)]
    before = deepcopy(existing)
    extended, report = shared.extend_event_order(existing, owners)
    assert len(extended) == 162 and extended[:80] == before and existing == before
    assert report['first80_unchanged'] is True
    assert report['first80_sha256_before'] == report['first80_sha256_after']
    assert extended[80]['name'] == 'TNFRSF10A_RNA' and extended[81]['reaction'] == 'vTL32'
    assert len({v['name'] for v in extended}) == 162
    with pytest.raises(ValueError): shared.extend_event_order(existing[:-1], owners)
    collision = deepcopy(existing); collision[0]['name'] = 'TNFRSF10A_RNA'
    with pytest.raises(ValueError): shared.extend_event_order(collision, owners)


def test_algebraic_rearrangement_does_not_silence_nested_denominator_zero_domain():
    # Algebraically equal away from zero, but the original inner division is
    # undefined at mRNA=0 or EIF4E=0. It cannot inherit the ordinary TL domain.
    rearranged = apply('divide', ci('kt'), apply('divide', apply('plus', ci('km'), ci('EIF4E')),
        apply('times', ci('m_G'), ci('EIF4E'), ci('Cytoplasm'))))
    parameters = {name: ET.Element('parameter', {'id': name, 'value': value, 'constant': 'true'})
        for name, value in [('kt', '.2'), ('km', '100')]}
    with pytest.raises(ValueError, match='denominator'):
        shared.translation_domain(rearranged, 'm_G', parameters)


def add_native_dimer(source, species):
    reactions = source.find('model/listOfReactions')
    reaction = ET.SubElement(reactions, 'reaction', {'id': 'native_dimer', 'reversible': 'false'})
    reactants = ET.SubElement(reaction, 'listOfReactants')
    for _ in range(2):
        ET.SubElement(reactants, 'speciesReference', {'species': species, 'stoichiometry': '1', 'constant': 'true'})
    return reaction


def test_unrelated_repeated_native_references_do_not_enter_the_birth_schema():
    # The authenticated primary source has this representation for Baxm dimers.
    # A membership query about mRNA must not validate unrelated native chemistry.
    registry, ledger = ledger_fixture(); owners = shared.select_shared_owners(registry, ledger)
    source = source_fixture(registry)
    add_native_dimer(source, 'P1')
    proof = shared.prove_shared_births(ET.tostring(source), registry, owners)
    assert proof['passed'] is True and proof['shared_gene_owners'] == 41


def test_repeated_selected_RNA_in_an_extra_reaction_is_still_rejected():
    registry, ledger = ledger_fixture(); owners = shared.select_shared_owners(registry, ledger)
    source = source_fixture(registry); add_native_dimer(source, 'm_TNFRSF10A')
    with pytest.raises(ValueError): shared.prove_shared_births(ET.tostring(source), registry, owners)


def test_repeated_selected_TC_product_keeps_the_strict_birth_stoichiometry_gate():
    registry, ledger = ledger_fixture(); owners = shared.select_shared_owners(registry, ledger)
    source = source_fixture(registry)
    products = node(source, 'reaction', 'vTC32').find('listOfProducts')
    ET.SubElement(products, 'speciesReference', {'species': 'm_TNFRSF10A', 'stoichiometry': '1', 'constant': 'true'})
    with pytest.raises(ValueError): shared.prove_shared_births(ET.tostring(source), registry, owners)
