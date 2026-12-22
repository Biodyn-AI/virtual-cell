"""Conditional gene-specific birth references; never a composition for a stock."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

OWNER_SPECS = (
    (32, 'TNFRSF10A', 'R', 'NM_003844.4', 'NP_003835.3'),
    (33, 'TNFRSF10B', 'R', 'NM_003842.5', 'NP_003833.4'),
    (35, 'CASP8', 'pC8', 'NM_001372051.1', 'NP_001358980.1'),
    (36, 'CASP10', 'pC8', 'NM_032977.4', 'NP_116759.2'),
    (38, 'CASP3', 'pC3', 'NM_004346.4', 'NP_004337.2'),
    (39, 'CASP7', 'pC3', 'NM_001227.5', 'NP_001218.1'),
    (44, 'BCL2', 'Bcl2c', 'NM_000633.3', 'NP_000624.2'),
    (45, 'BCL2L1', 'Bcl2c', 'NM_138578.3', 'NP_612815.1'),
    (46, 'MCL1', 'Bcl2c', 'NM_021960.5', 'NP_068779.1'),
    (65, 'PDGFRA', 'Pr', 'NM_006206.6', 'NP_006197.1'),
    (66, 'PDGFRB', 'Pr', 'NM_002609.4', 'NP_002600.1'),
    (71, 'PLCG1', 'PLCg', 'NM_002660.3', 'NP_002651.2'),
    (72, 'PLCG2', 'PLCg', 'NM_002661.5', 'NP_002652.2'),
    (73, 'PIK3CA', 'PI3KC1', 'NM_006218.4', 'NP_006209.2'),
    (74, 'PIK3CB', 'PI3KC1', 'NM_006219.3', 'NP_006210.1'),
    (75, 'PIK3CG', 'PI3KC1', 'NM_001282426.2', 'NP_001269355.1'),
    (76, 'PIK3CD', 'PI3KC1', 'NM_005026.5', 'NP_005017.3'),
    (77, 'PIK3R1', 'PI3KR1', 'NM_181523.3', 'NP_852664.1'),
    (78, 'PIK3R2', 'PI3KR1', 'NM_005027.4', 'NP_005018.2'),
    (79, 'PIK3R3', 'PI3KR1', 'NM_003629.4', 'NP_003620.3'),
    (80, 'PIK3R4', 'PI3KR1', 'NM_014602.3', 'NP_055417.1'),
    (82, 'RASGRP1', 'GRP', 'NM_005739.4', 'NP_005730.2'),
    (83, 'RASGRP3', 'GRP', 'NM_001139488.2', 'NP_001132960.1'),
    (84, 'NRAS', 'RasD', 'NM_002524.5', 'NP_002515.1'),
    (90, 'MAP2K1', 'MEK', 'NM_002755.4', 'NP_002746.1'),
    (91, 'MAP2K2', 'MEK', 'NM_030662.4', 'NP_109587.1'),
    (93, 'RPS6KA1', 'RSK', 'NM_002953.4', 'NP_002944.2'),
    (94, 'RPS6KA2', 'RSK', 'NM_021135.6', 'NP_066958.2'),
    (95, 'RPS6KA3', 'RSK', 'NM_004586.3', 'NP_004577.1'),
    (96, 'RPS6KA4', 'RSK', 'NM_003942.3', 'NP_003933.1'),
    (103, 'AKT1', 'AKT', 'NM_001382430.1', 'NP_001369359.1'),
    (104, 'AKT2', 'AKT', 'NM_001626.6', 'NP_001617.1'),
    (111, 'PRKCA', 'PKC', 'NM_002737.3', 'NP_002728.2'),
    (112, 'PRKCB', 'PKC', 'NM_002738.7', 'NP_002729.2'),
    (113, 'PRKCG', 'PKC', 'NM_002739.5', 'NP_002730.1'),
    (114, 'PRKCD', 'PKC', 'NM_006254.4', 'NP_006245.2'),
    (116, 'MAPK1', 'ERK', 'NM_002745.5', 'NP_002736.3'),
    (117, 'MAPK3', 'ERK', 'NM_002746.3', 'NP_002737.2'),
    (127, 'FGFR1', 'Fr', 'NM_023110.3', 'NP_075598.2'),
    (132, 'IRS1', 'IRS', 'NM_005544.3', 'NP_005535.1'),
    (133, 'IRS2', 'IRS', 'NM_003749.3', 'NP_003740.2'),
)
REFERENCE_PAIRS = tuple((gene, nm, np) for _, gene, _, nm, np in OWNER_SPECS)
REFERENCE_CONTRACT_SHA256 = '13040cff2573f84cbc414ff0c0a18472e009626c97162bbf13fac9c418931ea2'
ZERO_RNA_INDICES = (31, 44, 56, 57, 61, 62, 64, 67, 75, 76, 82, 113, 125, 129, 130, 134, 135, 141)
CODING_HELPER_SHA256 = '374a0a9936869efda9d7f08ffdb2bd2190f8f9c8f60b1a9aa9baa3688c1029c0'


def canonical_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def contract_digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


@lru_cache(maxsize=1)
def coding_tools():
    """Import only unchanged generic ordinary-record functions, on demand."""
    path = Path(__file__).resolve().parents[2]/'src/vhcell/cytoplasmic_encoding.py'
    if hashlib.sha256(path.read_bytes()).hexdigest() != CODING_HELPER_SHA256:
        raise ValueError('Accepted generic coding helper changed')
    spec = importlib.util.spec_from_file_location('accepted_shared_reference_coding', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def registry_rows(registry):
    rows = [dict(zip(registry['columns'], row)) for row in registry['rows']]
    if len(rows) != 141 or len({r['gene'] for r in rows}) != 141:
        raise ValueError('Complete unique141 source-gene registry required')
    return rows


def select_shared_owners(registry, mane):
    """Require every frozen supplemental candidate; never choose alternatives.

    Shared protein writers are a deliberate scenario class. The accepted old
    forty-owner selector and its single-writer rule are not imported or altered.
    """
    rows = registry_rows(registry)
    compartments = [c['id'] for c in registry['compartments']]
    if len(compartments) != len(set(compartments)) or 'Cytoplasm' not in compartments:
        raise ValueError('Unique source compartments required')
    cyto = compartments.index('Cytoplasm')
    writers = Counter(row['protein'] for row in rows if row['protein'])
    blocked = set(registry.get('preexisting_identity_review', {}))
    blocked.update(row[1] for row in registry.get('literal_annotation_disagreements', []))
    entries = {entry['gene']: entry for entry in mane['gene_entries']}
    summaries = {row['summary_record_index']: row for row in mane['selected_summary_rows']}
    if len(entries) != len(mane['gene_entries']) or len(summaries) != len(mane['selected_summary_rows']):
        raise ValueError('Unique MANE gene and summary identities required')
    references = coding_tools().contracts_from_ledger(mane, REFERENCE_PAIRS)
    sequence_records = {}
    for kind, filename in [('rna', 'refseq_rna.fna.gz'), ('protein', 'refseq_protein.faa.gz')]:
        for record in mane['selected_fasta_records'][filename]:
            key = (kind, record['accession'])
            if key in sequence_records:
                raise ValueError('Unique exact reference FASTA record required')
            sequence_records[key] = record
    owners = []
    for (index, gene, product, nm, np), reference in zip(OWNER_SPECS, references):
        row = rows[index-1]; entry = entries[gene]
        summary = summaries[entry['summary_candidates'][0]]
        for kind, accession in [('rna', nm), ('protein', np)]:
            record = sequence_records[(kind, accession)]
            if record.get('provider') != 'RefSeq' or record.get('kind') != kind:
                raise ValueError('Exact RefSeq molecule namespace required')
        for count_key, length_key in [('RNA_U_counts', 'RNA_length'), ('AA_counts', 'protein_length')]:
            counts, length = reference[count_key], reference[length_key]
            if (type(length) is not int or length <= 0 or any(type(n) is not int or n < 0 for n in counts.values())
                    or sum(counts.values()) != length):
                raise ValueError('Exact canonical nonnegative count/length contract required')
        if any(not re.fullmatch('[0-9a-f]{64}', str(reference[key]))
                for key in ('DNA_sha256', 'RNA_U_sha256', 'protein_sha256')):
            raise ValueError('Full normalized reference sequence digests required')
        if (row['gene'] != gene or row['protein'] != product or gene in blocked or writers[product] < 2
                or any(row[key] != cyto for key in ('rna_compartment', 'TC_extent_compartment',
                    'protein_compartment', 'TL_extent_compartment'))
                or row['EIF4E_dependency'] != 1
                or entry['status'] != 'MANE_reference_candidates_SPARCED_isoform_unresolved'
                or summary['MANE_status'] != 'MANE Select'
                or summary['Ensembl_Gene'].split('.')[0] != row['input_RNA_ENSEMBL'].split('.')[0]
                or (reference['symbol'], reference['RNA_accession'], reference['protein_accession']) != (gene, nm, np)):
            raise ValueError('Frozen shared-stock source/reference candidate is not qualified: '+gene)
        owners.append({'index': index, 'gene': gene, 'RNA': 'm_'+gene, 'product': product,
            'RNA_accession': nm, 'protein_accession': np, 'MANE_summary_record_index': summary['summary_record_index'],
            'shared_writer_indices': [i for i, other in enumerate(rows, 1) if other['protein'] == product],
            'extent_compartment': 'Cytoplasm', 'product_compartment': 'Cytoplasm',
            'reference_cell_isoform_assigned': False, 'aggregate_stock_composition_assigned': False,
            'functional_stock_identity_validated': False,
            'functional_role_caveat': {
                'PIK3R4': 'VPS15/classIII PI3K role is not validated by the native PI3KR1 lump; body-only reference scenario.',
                'PIK3CG': 'ClassIB catalytic subunit/adapters are not validated by the native PI3KC1 lump; body-only reference scenario.'
            }.get(gene, 'Native shared-stock interactions retain source lumping assumptions; no gene-resolved functional identity claim.')})
    if len(owners) != 41 or len({owner['product'] for owner in owners}) != 17:
        raise ValueError('Exactly41 supplementary owners in17 source shared stocks required')
    return owners


def tag(node):
    return node.tag.rsplit('}', 1)[-1]


def child(node, name):
    return next((item for item in node if tag(item) == name), None)


def children(node, name):
    group = child(node, name)
    return list(group) if group is not None else []


def indexed(nodes):
    result = {node.get('id'): node for node in nodes}
    if None in result or len(result) != len(nodes):
        raise ValueError('Unique nonempty source identifiers required')
    return result


def references(reaction, group):
    values = {}
    for ref in children(reaction, group):
        symbol = ref.get('species')
        if (not symbol or symbol in values or len(ref) or ref.get('constant', 'true') != 'true'):
            raise ValueError('Literal unique constant species references required')
        values[symbol] = Fraction(ref.get('stoichiometry', '1'))
    return values


def expression(reaction):
    law = child(reaction, 'kineticLaw')
    if law is None or children(law, 'listOfParameters') or children(law, 'listOfLocalParameters'):
        raise ValueError('Unshadowed source kinetic law required')
    math = child(law, 'math')
    if math is None or len(math) != 1:
        raise ValueError('One literal MathML expression required')
    return math[0]


def identifier(node):
    if tag(node) != 'ci' or len(node) or not (node.text or '').strip():
        raise ValueError('Literal source symbol required')
    return node.text.strip()


def factorize(node, inverse=False):
    """Collect product/quotient factors only; this does not evaluate a law."""
    if tag(node) == 'apply' and len(node):
        operator, args = tag(node[0]), list(node)[1:]
        if operator == 'times' and args:
            numerator, denominator = [], []
            for arg in args:
                n, d = factorize(arg, inverse); numerator.extend(n); denominator.extend(d)
            return numerator, denominator
        if operator == 'divide' and len(args) == 2:
            if inverse:
                # Inverting a quotient can remove an original zero-domain
                # restriction. The fixed source template needs no such rewrite.
                raise ValueError('Nested denominator division is outside the regular source template')
            n1, d1 = factorize(args[0], inverse); n2, d2 = factorize(args[1], not inverse)
            return n1+n2, d1+d2
    return ([], [node]) if inverse else ([node], [])


def positive_parameter(name, parameters, *, allow_zero=False):
    if name not in parameters or parameters[name].get('constant', 'true') != 'true':
        raise ValueError('Fixed source parameter required')
    value = Fraction(parameters[name].get('value', ''))
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError('Positive source denominator or nonnegative multiplier required')
    return str(value)


def translation_domain(node, rna, parameters):
    numerator, denominator = factorize(node)
    symbols = [identifier(item) for item in numerator]
    if (len(symbols) != 4 or any(symbols.count(name) != 1 for name in (rna, 'EIF4E', 'Cytoplasm'))
            or len(denominator) != 1):
        raise ValueError('Own RNA/EIF4E/Cytoplasm linear translation template required')
    multiplier = next(name for name in symbols if name not in (rna, 'EIF4E', 'Cytoplasm'))
    fixed_rate = positive_parameter(multiplier, parameters, allow_zero=True)
    addition = denominator[0]
    if tag(addition) != 'apply' or len(addition) != 3 or tag(addition[0]) != 'plus':
        raise ValueError('Fixed Km plus EIF4E denominator required')
    terms = [identifier(item) for item in list(addition)[1:]]
    if terms.count('EIF4E') != 1:
        raise ValueError('One EIF4E denominator occurrence required')
    km = next(term for term in terms if term != 'EIF4E')
    fixed_km = positive_parameter(km, parameters)
    return {'rate_parameter': multiplier, 'rate_fraction': fixed_rate, 'Km_parameter': km, 'Km_fraction': fixed_km}


def law_digest(node):
    def clean(item):
        return [tag(item), sorted(item.attrib.items()), (item.text or '').strip(), [clean(c) for c in item]]
    return contract_digest(clean(node))


def prove_shared_births(xml, registry, owners):
    """Structural source proof, conditional on later regular rate evaluations.

    The production worker authenticates XML bytes BEFORE calling this function.
    Synthetic tests supply manufactured XML. No source rate/RHS is evaluated.
    """
    rows = registry_rows(registry); model = child(ET.fromstring(xml), 'model')
    if model is None or model.get('timeUnits') != 'second' or model.get('conversionFactor') is not None:
        raise ValueError('Original second-clock model with no conversion factor required')
    if any(children(model, name) for name in ('listOfRules', 'listOfEvents', 'listOfInitialAssignments', 'listOfFunctionDefinitions')):
        raise ValueError('No source assignment/event/function changes allowed')
    species = indexed(children(model, 'listOfSpecies'))
    parameters = indexed(children(model, 'listOfParameters'))
    compartments = indexed(children(model, 'listOfCompartments'))
    reactions = indexed(children(model, 'listOfReactions'))
    if any(node.get('constant', 'true') != 'true' for node in parameters.values()):
        raise ValueError('All original source parameters must remain fixed')
    if (any(node.get('conversionFactor') is not None for node in species.values())
            or set(species)&(set(parameters)|set(compartments)) or set(parameters)&set(compartments)):
        raise ValueError('Unambiguous source symbols and no species conversion factors required')
    cyto = compartments['Cytoplasm']
    if cyto.get('constant', 'true') != 'true' or Fraction(cyto.get('size', '')) <= 0 or cyto.get('units') != 'litre':
        raise ValueError('Fixed positive literal Cytoplasm volume required')
    expected_TL = {'vTL'+str(i): row['protein'] for i, row in enumerate(rows, 1) if row['protein']}
    observed_TL = {name: reaction for name, reaction in reactions.items() if re.fullmatch(r'vTL\d+', name)}
    if set(expected_TL) != set(observed_TL):
        raise ValueError('Complete source137-TL writer family required')
    writers = {}
    for name, reaction in observed_TL.items():
        products = references(reaction, 'listOfProducts')
        if references(reaction, 'listOfReactants') or products != {expected_TL[name]: 1} or reaction.get('reversible') != 'false':
            raise ValueError('Every registered TL must retain its literal sole+1 product')
        writers.setdefault(expected_TL[name], []).append(int(name[3:]))
    if [owner['index'] for owner in owners] != [spec[0] for spec in OWNER_SPECS]:
        raise ValueError('Exact ordered supplemental owners required')
    proof_rows = []
    for owner in owners:
        index, gene, product = owner['index'], owner['gene'], owner['product']; rna = 'm_'+gene
        for name in (rna, product, 'EIF4E'):
            source = species[name]
            if (source.get('compartment') != 'Cytoplasm' or source.get('boundaryCondition', 'false') != 'false'
                    or source.get('constant', 'false') != 'false' or source.get('hasOnlySubstanceUnits', 'false') != 'false'):
                raise ValueError('Dynamic concentration-mode Cytoplasm source owners required')
        tc, decay, tl = (reactions[name+str(index)] for name in ('vTC', 'vTCd', 'vTL'))
        if (references(tc, 'listOfReactants') or references(tc, 'listOfProducts') != {rna: 1}
                or references(decay, 'listOfReactants') != {rna: 1} or references(decay, 'listOfProducts')):
            raise ValueError('Own RNA sole transcription/decay stoichiometry required')
        # This is a membership query, not validation of every native reaction.
        # Unrelated dimers can legally repeat a species reference. The selected
        # TC/TCd/TL reactions retain their strict literal-reference checks above.
        participants = [name for name, reaction in reactions.items()
            if any(ref.get('species') == rna for group in ('listOfReactants', 'listOfProducts')
                for ref in children(reaction, group))]
        if set(participants) != {'vTC'+str(index), 'vTCd'+str(index)}:
            raise ValueError('No hidden RNA writer/consumer may be ignored')
        if sorted(writers[product]) != owner['shared_writer_indices']:
            raise ValueError('Complete shared-stock TL writer identity differs')
        tc_math, tl_math = expression(tc), expression(tl)
        tc_symbols = [(node.text or '').strip() for node in tc_math.iter() if tag(node) == 'ci']
        if ('ag_'+gene not in tc_symbols or tc_symbols.count('Cytoplasm') != 1
                or set(tc_symbols)-(set(species)|set(parameters)|set(compartments))):
            raise ValueError('Own promoter and literal Cytoplasm transcription extent required')
        numerator, denominator = factorize(tc_math)
        if sum(tag(item) == 'ci' and identifier(item) == 'Cytoplasm' for item in numerator) != 1:
            raise ValueError('Transcription extent must contain the unchanged volume factor')
        modifiers = [node.get('species') for node in children(tl, 'listOfModifiers')]
        if len(modifiers) != 2 or set(modifiers) != {rna, 'EIF4E'}:
            raise ValueError('Only own RNA and EIF4E translation modifiers required')
        domain = translation_domain(tl_math, rna, parameters)
        proof_rows.append({'index': index, 'gene': gene, 'product': product,
            'RNA_writers': ['vTC'+str(index), 'vTCd'+str(index)],
            'shared_TL_indices': sorted(writers[product]), 'TC_law_digest': law_digest(tc_math),
            'TL_law_digest': law_digest(tl_math), 'translation_parameters': domain,
            'TL_domain': 'mRNA>=0,EIF4E>=0; fixed positive Km'})
    return {'schema': 'shared_stock_birth_proof_v2', 'passed': True,
        'source_sha256': hashlib.sha256(xml).hexdigest(), 'shared_gene_owners': 41,
        'shared_stocks': 17, 'TC_TL_all_Cytoplasm': True, 'source_rate_evaluations': 0,
        'old40_selector_modified': False, 'cytoplasm_size_literal': cyto.get('size'),
        'functional_stock_identity_validated': False,
        'extent_to_mol': 'Preserve literal nM*litre extents; conversion factor1e-9, no rescaling.',
        'owners': proof_rows,
        'scope': 'Conditional gene-specific reference bodies per birth law. Shared phenotype stocks, losses, recycling, processing, origin fractions and physical isoforms remain unresolved.'}


def extend_event_order(existing_events, owners):
    if len(existing_events) != 80 or len({row['name'] for row in existing_events}) != 80:
        raise ValueError('Exact caller-authenticated old80 events required')
    extended = [dict(event) for event in existing_events]
    for owner in owners:
        for kind, prefix, product in [('RNA', 'vTC', owner['RNA']), ('protein', 'vTL', owner['product'])]:
            extended.append({'name': owner['gene']+'_'+kind, 'reaction': prefix+str(owner['index']),
                'gene': owner['gene'], 'product': product, 'extent_compartment': 'Cytoplasm', 'product_compartment': 'Cytoplasm'})
    if len(extended) != 162 or len({row['name'] for row in extended}) != 162 or len({row['reaction'] for row in extended}) != 162:
        raise ValueError('Distinct old80 and supplemental82 event identities required')
    before, after = contract_digest(existing_events), contract_digest(extended[:80])
    if before != after:
        raise ValueError('Original80 event dictionary/order changed')
    return extended, {'first80_unchanged': True, 'first80_sha256_before': before,
        'first80_sha256_after': after, 'extended162_sha256': contract_digest(extended),
        'rate_arrays_read_or_generated': False}
