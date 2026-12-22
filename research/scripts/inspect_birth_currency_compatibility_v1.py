"""Compile a public, conditional birth-currency interface; execute no model."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import time


ROOT = Path(__file__).resolve().parents[1]
PHASE = 'birth_currency_compatibility_v1'
POLICY = 'results/resource_budget_phase_v101.json'
RESULT = 'results/birth_currency_compatibility_v1.json'
AUTHOR_FILES = ('scripts/inspect_birth_currency_compatibility_v1.py',
    'tests/test_birth_currency_compatibility_v1.py', 'docs/BIRTH_CURRENCY_COMPATIBILITY_V1_PLAN.md')
ROOT_PRODUCER = 'code_history/review_birth_currency_compatibility_root_v1.py'
SAVED_PRODUCER = 'code_history/review_birth_currency_compatibility_saved_v1.py'
APPROVALS = ('results/birth_currency_compatibility_root_review_v1.json',
    'results/birth_currency_compatibility_prelaunch_review_v1.json')
DRAFT = 'models/birth_currency_compatibility_draft_v1.json'
FINAL = 'models/birth_currency_compatibility_v1.json'
PHASE_FILES = (*AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER,
    'results/birth_currency_compatibility_saved_review_v1.json', DRAFT, FINAL,
    *APPROVALS, RESULT, 'results/birth_currency_compatibility_preservation_v1.json')
FIRST = 'models/four_gene_resources_v1.json'
ENCODING = 'models/cytoplasmic_encoding_v1.json'
SHARED = 'runs/shared_stock_encoding_v2/summary.json'
V4 = 'runs/cytoplasmic_resources_v4/summary.json'
V4_CLOSURE = 'results/cytoplasmic_resources_preservation_v4.json'
REGISTRY = 'results/expression_birth_registry_v1.json'
PROTEIN_SOURCE = 'src/vhcell/biosynthesis.py'
RNA_SOURCE = 'src/vhcell/rna_biosynthesis.py'
ASSEMBLY = 'src/vhcell/task_assembly_v3.py'
LEGACY_ASSEMBLY = 'src/vhcell/task_assembly_v2.py'
PRODUCERS = 'results/first_coupling_trna_producers.json'
CORE = 'src/vhcell/glycolysis_minute_reference_v1.py'
KINETIC_RESULT = 'results/glycolysis_minute_reference_v2.json'
KINETIC_CLOSURE = 'results/glycolysis_minute_reference_preservation_v2.json'
FIXED_PINS = {
    POLICY: 'b15d112ec97e9b6978c217a938cc33e972c16136f925cfc6a079a9020a822a42',
    FIRST: '828d34e2f994a63d310d11943ebdcda889c2839c5b12f49da76097b292a3dcb1',
    ENCODING: 'bc06fc350dabdc9b2a828143cbed1cd65e89792b959b1ab69d5b14166debb024',
    SHARED: '7c476b69e2f759b7d2a00fc2e5f952aa7a0dad00a58a266de9daf22bd59fda20',
    V4: '8006d707af06a0774c83d6756eec9d68560d3e025bef6d806b8ec4791c0ede60',
    V4_CLOSURE: 'be76f23f754b7dd182bdb59fd1599c3064998cb328abb44496813c0a16f8f3fe',
    REGISTRY: '43f896582f635ab14984197958e3eb37720c135dd159210f98489181c0af36f4',
    PROTEIN_SOURCE: 'b2b2b0fb1cab21fd2621cb0aec9994aea62a806641e6b97ac891ed49e3363664',
    RNA_SOURCE: '925927da784feb66cdf36765e1135e5da36dc3e9cb684e52415b4ae2181c8adf',
    ASSEMBLY: '523cc36db0a88aeb3a64c3e8c5be83509e3938c73914915f805f7413fda0968a',
    LEGACY_ASSEMBLY: '87118260d88ecb93bd8677d818d94b24e990aacdfaf3a57a366d431b561a8fc0',
    PRODUCERS: '9ee48d04df302112c725c371950883b09c78987d07c45b4385c9086004ad028f',
    CORE: 'a133f2634ddd0eb241efc542b1d20b9879189f399f9273f9499e7a3922652653',
    KINETIC_RESULT: '0102876f589b293b98f5681c9d2c8031ca721756d768a2a131763be7496e4a66',
    KINETIC_CLOSURE: '3fc3c5ebc2ebfa963112e7e51b1291ae33e9c237c3dc6109bc845e56cdd6796f',
}
INPUTS = (*FIXED_PINS, *AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER)
LIMITS = {'CPU_seconds': 30, 'whole_wall_seconds': 60, 'RSS_bytes': 268435456,
    'prelaunch_MemAvailable_bytes': 7516192768, 'live_MemAvailable_bytes': 6442450944,
    'CPU_affinity': [0], 'core_limit': 0}
AA = 'ACDEFGHIKLMNPQRSTVWY'
RESOURCE_ROLES = ['free_AA', 'charged_tRNA', 'empty_tRNA', 'ATP', 'AMP', 'PPi',
                  'GTP', 'GDP', 'Pi', 'water', 'proton', 'CTP', 'UTP']
IDENTITY_STATUSES = ['absent_dynamic_species', 'clamped_not_consumable', 'species_basis_unproved',
                     'generic_NTP_not_GTP', 'compartment_and_species_basis_unproved']
BLOCKERS = [
    'missing_dynamic_currency_including_PPi_specific_NTP_and_tRNA',
    'task_and_source_birth_compartments_differ',
    'core_protonation_Mg_and_chemical_species_identity_unproved',
    'quantity_basis_constant_volume_and_aqueous_volume_unresolved',
    'physical_input_birth_rate_normalization_unresolved',
    'ATPase_background_partition_and_double_counting_unresolved',
    'diagnostic_only_clamped_Phenylalanine_not_consumable',
    'generic_NTP_is_not_specific_GTP',
    'V4_reference_usage_and_shared_stock_ownership_unresolved',
    'processing_initiation_and_other_overhead_not_supplied',
    'diagnostic_only_selected_native_charger_is_not_unique_feasible_route_proof',
]
RECIPES = {
    'RNA_primary': 'Nucleus: -sum_b count[b]*NTP[b] +(L-1)*PPi +1*RNA5PPP_token',
    'protein_primary': ('Cytoplasm: -sum_a count[a]*charged_tRNA[a] '
        '+sum_a count[a]*empty_tRNA[a] -g*GTP +g*GDP +g*Pi '
        '-(g+1)*water +(L+g)*proton +1*chain_token; g=2*(L-1)'),
    'native_charger_diagnostic': ('Additional formal branch only: primary protein '
        '+sum_a count[a]*declared_native_charger[a]; cancel only exact tRNA IDs. '
        'No universal ATP lower bound or feasible-route ownership claim.'),
}


def require(condition, code):
    if not condition:
        raise ValueError(code)


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                       allow_nan=False) + '\n').encode('utf-8')


def contract_digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    def unique(pairs):
        output = {}
        for key, value in pairs:
            require(key not in output, 'DUPLICATE_JSON_KEY')
            output[key] = value
        return output
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('NONFINITE_JSON')))


def literal_assignments(source):
    """Read literal constants, never import or execute the source module."""
    output = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            output[node.targets[0].id] = node.value
    return output


def charging_contract(aa_bindings, currencies, receipt):
    """Expand the explicitly marked native charger; preserve alternate evidence.

    The receipt is a producer inventory, not a proof that alternative pathways
    are inactive, infeasible, or more expensive. No native model is loaded.
    """
    require(set(aa_bindings) == set(AA), 'AA_BINDINGS')
    chosen, alternatives, contexts = {}, [], []
    models = receipt['models']
    require(type(models) is list and len(models) == 2, 'CHARGING_CONTEXTS')
    for model_index, model in enumerate(models):
        require(model['model'] not in contexts, 'CHARGING_CONTEXTS')
        contexts.append(model['model'])
        rows = model['amino_acids']
        require(len(rows) == 20 and {row['aa'] for row in rows} == set(AA), 'CHARGING_AA_ROWS')
        for row_index, row in enumerate(rows):
            aa = row['aa']; free, charged, empty, _ = aa_bindings[aa]
            require(row['charged_id'] == charged and row['empty_id'] == empty, 'CHARGING_IDENTITY')
            expected = {free: -1, charged: 1, empty: -1,
                currencies['ATP'][0]: -1, currencies['AMP'][0]: 1, currencies['PPi'][0]: 1}
            native = []
            for producer_index, producer in enumerate(row['producers']):
                if producer.get('native_charger') is True:
                    require(producer['direction'] == 'forward'
                        and producer['charged_coefficient_in_direction'] == 1
                        and producer['boundary'] is False, 'CHARGING_DIRECTION')
                    coefficients = producer['stoichiometry']
                    require(set(coefficients) == set(expected)
                        and all(type(value) in (int, float) and value == expected[key]
                                for key, value in coefficients.items()), 'CHARGING_CHEMISTRY')
                    native.append(expected)
                else:
                    alternatives.append({'context': model['model'], 'aa': aa,
                        'reaction': producer['reaction'], 'pointer': [model_index, row_index, producer_index],
                        'record_sha256': contract_digest(producer)})
            require(len(native) == 1, 'CHARGING_UNIQUE_MARKED_NATIVE')
            require(aa not in chosen or chosen[aa] == native[0], 'CHARGING_CONTEXT_PARITY')
            chosen[aa] = native[0]
    return chosen, {'contexts': contexts, 'native_chargers_per_context': 20,
        'alternate_producers': alternatives, 'receipt_sha256': contract_digest(receipt)}


def source_task_contract(protein_text, rna_text, receipt, assembly_text, legacy_text):
    protein = literal_assignments(protein_text); rna = literal_assignments(rna_text)
    aa = ast.literal_eval(protein['AA_BINDINGS']); currencies = ast.literal_eval(protein['CURRENCIES'])
    ntps = ast.literal_eval(rna['NTP_BINDINGS']); ppi = ast.literal_eval(rna['PPI_BINDING'])
    require(set(currencies) == {'ATP', 'AMP', 'PPi', 'GTP', 'GDP', 'Pi', 'water', 'proton'}
        and set(ntps) == set('ACGU'), 'TASK_CURRENCY_KEYS')
    # These are pinned, reviewed source bodies. Retain their syntax identities
    # alongside the small literal recipe rather than invoking COBRA builders.
    for text in (assembly_text, legacy_text):
        tree = ast.parse(text)
        require(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == 'build_rna_task' and any(keyword.arg == 'compartment'
                and isinstance(keyword.value, ast.Constant) and keyword.value.value == 'n'
                for keyword in node.keywords) for node in ast.walk(tree)), 'NUCLEAR_TASK_SOURCE')
    chargers, evidence = charging_contract(aa, currencies, receipt)
    return {'aa_bindings': aa, 'currencies': currencies, 'ntp_bindings': ntps,
        'ppi_binding': ppi, 'chargers': chargers, 'producer_evidence': evidence}


def source_kinetic_basis(source):
    literals = literal_assignments(source)
    initial = literals['_NOMINAL_INITIAL_STATE']
    require(isinstance(initial, ast.Dict), 'KINETIC_STATE_DECLARATION')
    states = [ast.literal_eval(key) for key in initial.keys]
    reactions = ast.literal_eval(literals['_REACTIONS'])
    active = {state for column in reactions.values() for state, value in column.items() if value}
    require(len(states) == 27 and len(set(states)) == 27 and active <= set(states), 'KINETIC_STATE_ORDER')
    return {'states': states, 'clamped': [state for state in states if state not in active],
        'concentration_unit': ast.literal_eval(literals['CONCENTRATION_UNIT']),
        'time_unit': ast.literal_eval(literals['TIME_UNIT']),
        'compartment': 'effective_cytosol', 'chemical_species_basis': 'unresolved'}


def validate_reference(row):
    require(type(row) is dict and row.get('kind') in ('RNA', 'protein')
        and type(row.get('event')) is str and 0 < len(row['event']) <= 80
        and type(row.get('reference')) is str and 0 < len(row['reference']) <= 80
        and type(row.get('length')) is int and 1 <= row['length'] <= (1000000 if row['kind'] == 'RNA' else 100000)
        and type(row.get('counts')) is dict and bool(row['counts'])
        and type(row.get('sequence_sha256')) is str
        and re.fullmatch('[0-9a-f]{64}', row['sequence_sha256'])
        and type(row.get('pointer')) is list and len(row['pointer']) == 3
        and type(row['pointer'][0]) is int and row['pointer'][0] in (0, 1, 2)
        and type(row['pointer'][1]) is int and row['pointer'][1] >= 0
        and type(row['pointer'][2]) is str and row['pointer'][2] == row['kind'], 'REFERENCE_ROW')
    alphabet = set('ACGU' if row['kind'] == 'RNA' else AA)
    require(set(row['counts']) <= alphabet and all(type(value) is int and value >= 0
        for value in row['counts'].values()) and sum(row['counts'].values()) == row['length'], 'REFERENCE_COUNTS')


def resource_column(reference, task, expand_charging=False):
    """Return exact resource coefficients; the accounting product is separate.

    PRIMARY proteins consume charged tRNA and return empty tRNA. The optional
    diagnostic adds only the explicitly marked native charging reactions.
    It asserts no route uniqueness, physiological usage, or complete cost.
    """
    validate_reference(reference)
    counts, length = reference['counts'], reference['length']
    column = {}
    def add(identifier, coefficient):
        require(type(coefficient) is int, 'INTEGER_STOICHIOMETRY')
        column[identifier] = column.get(identifier, 0) + coefficient
    if reference['kind'] == 'RNA':
        for base, count in counts.items():
            add(task['ntp_bindings'][base][0] + 'n', -count)
        add(task['ppi_binding'][0] + 'n', length - 1)
    else:
        for aa, count in counts.items():
            free, charged, empty, _ = task['aa_bindings'][aa]
            add(charged, -count); add(empty, count)
            if expand_charging:
                expected = {free: -1, charged: 1, empty: -1,
                    task['currencies']['ATP'][0]: -1, task['currencies']['AMP'][0]: 1,
                    task['currencies']['PPi'][0]: 1}
                require(task['chargers'][aa] == expected, 'CHARGING_CHEMISTRY')
                for identifier, coefficient in task['chargers'][aa].items():
                    add(identifier, count * coefficient)
        gtp = 2 * (length - 1)
        for name, coefficient in [('GTP', -gtp), ('GDP', gtp), ('Pi', gtp),
                                  ('water', -(gtp + 1)), ('proton', length + gtp)]:
            add(task['currencies'][name][0], coefficient)
    return {identifier: coefficient for identifier, coefficient in sorted(column.items()) if coefficient}


def resource_basis(task, kinetic):
    """Formal labels are candidates only; none proves chemical-pool identity."""
    require(kinetic.get('concentration_unit') == 'M' and kinetic.get('time_unit') == 'minute'
        and kinetic.get('chemical_species_basis') == 'unresolved'
        and 'Phenylalanine' in kinetic['clamped']
        and {'ATP', 'AMP', 'Phosphate', 'NTP', 'NDP', 'Phenylalanine'} <= set(kinetic['states']), 'KINETIC_BASIS')
    rows = {}
    def add(identifier, role, compartment, candidate=None, reason='absent_dynamic_species'):
        require(identifier not in rows, 'RESOURCE_ID_COLLISION')
        rows[identifier] = [identifier, RESOURCE_ROLES.index(role), compartment, candidate,
                            IDENTITY_STATUSES.index(reason)]
    for aa, (free, charged, empty, _) in task['aa_bindings'].items():
        add(free, 'free_AA', 'c', 'Phenylalanine' if aa == 'F' else None,
            'clamped_not_consumable' if aa == 'F' else 'absent_dynamic_species')
        add(charged, 'charged_tRNA', 'c'); add(empty, 'empty_tRNA', 'c')
    for name, binding in task['currencies'].items():
        candidate = {'ATP': 'ATP', 'AMP': 'AMP', 'Pi': 'Phosphate'}.get(name)
        add(binding[0], name, 'c', candidate,
            'species_basis_unproved' if candidate else 'generic_NTP_not_GTP' if name == 'GTP' else 'absent_dynamic_species')
    for binding in task['ntp_bindings'].values():
        add(binding[0] + 'n', binding[1], 'n', 'ATP' if binding[1] == 'ATP' else None,
            'compartment_and_species_basis_unproved' if binding[1] == 'ATP' else 'absent_dynamic_species')
    add(task['ppi_binding'][0] + 'n', 'PPi', 'n')
    return [rows[key] for key in sorted(rows)]


def compile_ledger(references, event_registry, task_contract, kinetic_basis):
    """Reconstruct every term, without assigning any accepted dynamic mapping."""
    require(type(references) is list and 1 <= len(references) <= 162, 'REFERENCE_COUNT')
    for reference in references:
        validate_reference(reference)
    require(len({row['event'] for row in references}) == len(references), 'DUPLICATE_EVENT')
    typed_basis = resource_basis(task_contract, kinetic_basis)
    by_id = {row[0]: row for row in typed_basis}
    primary, diagnostic, candidates, diagnostic_candidates, events = [], [], [], [], []
    terms = [0, 0]; candidate_terms = [0, 0]; blocker_counts = [0] * len(BLOCKERS)
    for index, reference in enumerate(references):
        event = reference['event']; require(event in event_registry, 'SOURCE_EVENT')
        source = event_registry[event]
        require(source['compartment'] in ('Cytoplasm', 'Nucleus', 'Extracellular', 'Mitochondrion')
            and type(source['source_registry_row']) is int and source['source_registry_row'] >= 0,
            'SOURCE_COMPARTMENT')
        task_compartment = 'Nucleus' if reference['kind'] == 'RNA' else 'Cytoplasm'
        columns = [resource_column(reference, task_contract),
                   resource_column(reference, task_contract, expand_charging=True)]
        for branch, (column, storage, label_storage) in enumerate(zip(columns,
                (primary, diagnostic), (candidates, diagnostic_candidates))):
            require(set(column) <= set(by_id), 'UNDECLARED_RESOURCE_TERM')
            # The product token has no dynamic ownership and is retained once
            # per event, independently of the resource residual/mapping.
            storage.append([event, task_compartment, sorted(column.items()), ['accounting_product', 1]])
            labels = [[identifier, by_id[identifier][3], coefficient] for identifier, coefficient in column.items()
                      if by_id[identifier][3] is not None]
            label_storage.append([event, labels]); terms[branch] += len(column)
            candidate_terms[branch] += len(labels)
        mask = sum(1 << item for item in (0, 2, 3, 4, 5, 8, 9))
        if task_compartment != source['compartment']: mask |= 1 << 1
        if reference['counts'].get('F', 0) and reference['kind'] == 'protein': mask |= 1 << 6
        if ((reference['kind'] == 'RNA' and reference['counts'].get('G', 0))
                or (reference['kind'] == 'protein' and reference['length'] > 1)):
            mask |= 1 << 7
        if reference['kind'] == 'protein': mask |= 1 << 10
        for item in range(len(BLOCKERS)):
            blocker_counts[item] += bool(mask & (1 << item))
        events.append([index, *reference['pointer'][:2], 0 if reference['kind'] == 'RNA' else 1,
            reference['length'], source['source_registry_row'],
            0 if source['compartment'] == 'Cytoplasm' else 1 if source['compartment'] == 'Nucleus'
            else 2 if source['compartment'] == 'Extracellular' else 3,
            1 if task_compartment == 'Nucleus' else 0, len(columns[0]), len(columns[1]), mask])
    def branch_summary(columns, labels, branch):
        checksum = contract_digest(columns)
        return {'full_columns_sha256': checksum, 'strict_residual_columns_sha256': checksum,
            'formal_label_candidate_columns_sha256': contract_digest(labels),
            'nonzero_resource_terms': terms[branch], 'formal_label_candidate_terms': candidate_terms[branch]}
    return {'schema': 'birth_currency_compatibility_ledger_v1', 'ledger_integrity_passed': True,
        'complete_birth_join_ready': False, 'events_total': len(references),
        'RNA_events': sum(row['kind'] == 'RNA' for row in references),
        'protein_events': sum(row['kind'] == 'protein' for row in references),
        'reference_branch': 'accepted_cytoplasmic_resources_V4_unchanged',
        'historical_PTEN_reference_substituted': False,
        'reference_manifest_sha256': contract_digest(references),
        'source_event_manifest_sha256': contract_digest([[row['event'], event_registry[row['event']]] for row in references]),
        'reference_sources': [FIRST, ENCODING, SHARED],
        'reference_pointer_definition': ['references[index]', 'contracts[index]:RNA_U_counts|AA_counts',
            'metadata.reference_contracts[index]:RNA_U_counts|AA_counts'],
        'events_columns': ['event_index', 'reference_source', 'reference_row', 'kind_0RNA_1protein',
            'length', 'source_registry_row', 'source_compartment_0c_1n_2e_3m', 'task_compartment_0c_1n',
            'primary_resource_terms', 'diagnostic_resource_terms', 'blocker_bitmask'],
        'events': events, 'shared_recipes': RECIPES,
        'resource_basis_columns': ['native_id', 'role_index', 'task_compartment', 'candidate_core_label', 'identity_status_index'],
        'resource_role_definitions': RESOURCE_ROLES, 'resource_identity_status_definitions': IDENTITY_STATUSES,
        'resource_basis': typed_basis, 'blocker_definitions': BLOCKERS,
        'blocker_mask_scope': 'union of primary and additional diagnostic; bits6and10 diagnostic only',
        'events_with_blocker': blocker_counts, 'strictly_identified_resource_terms': 0,
        'primary': branch_summary(primary, candidates, 0),
        'native_charger_diagnostic': {**branch_summary(diagnostic, diagnostic_candidates, 1),
            'unique_native_route_claimed': False, 'universal_ATP_lower_bound_claimed': False,
            'producer_evidence': task_contract['producer_evidence']},
        'unresolved_gates': {'chemical_species_and_Mg': True, 'constant_volume': True,
            'physical_birth_input_units': True, 'ATPase_partition': True,
            'reference_cell_usage': True, 'nuclear_processing_export': True},
        'coupled_simulation_validated': False, 'amounts_rates_or_normalization_computed': False}


def prepare_references(first, encoding, shared, accepted):
    """Preserve V4's exact reference branch, including its original PTEN pair."""
    rows = []
    require(len(first['references']) == 8 and len(encoding['contracts']) == 36
        and shared['passed'] is True and len(shared['metadata']['reference_contracts']) == 41, 'REFERENCE_SOURCE_SIZES')
    for index, row in enumerate(first['references']):
        rows.append({**row, 'pointer': [0, index, row['kind']]})
    for source_index, contracts_list in ((1, encoding['contracts']),
            (2, shared['metadata']['reference_contracts'])):
        for index, contract in enumerate(contracts_list):
            for kind in ('RNA', 'protein'):
                rna = kind == 'RNA'
                rows.append({'event': contract['symbol'] + ('_RNA' if rna else '_protein'), 'kind': kind,
                    'reference': contract['RNA_accession' if rna else 'protein_accession'],
                    'length': contract['RNA_length' if rna else 'protein_length'],
                    'counts': contract['RNA_U_counts' if rna else 'AA_counts'],
                    'sequence_sha256': contract['RNA_U_sha256' if rna else 'protein_sha256'],
                    'pointer': [source_index, index, kind]})
    require(accepted['passed'] is True and accepted['references_columns'] ==
        ['event', 'kind', 'reference', 'length', 'sequence_sha256'] and len(rows) == 162, 'ACCEPTED_REFERENCE_MANIFEST')
    require([[row[key] for key in accepted['references_columns']] for row in rows]
        == accepted['references_rows'], 'V4_REFERENCE_BRANCH_CHANGED')
    return rows


def prepare_registry(registry, references):
    require(registry['passed_static_registry'] is True and registry['columns'] ==
        ['gene', 'input_RNA_ENSEMBL', 'protein', 'rna_compartment', 'input_rna_compartment',
         'TC_extent_compartment', 'protein_compartment', 'TL_extent_compartment', 'EIF4E_dependency'], 'REGISTRY_SCHEMA')
    by_gene = {row[0]: (index, row) for index, row in enumerate(registry['rows'])}
    require(len(by_gene) == len(registry['rows']), 'REGISTRY_UNIQUE_GENE')
    output = {}
    for reference in references:
        gene, suffix = reference['event'].rsplit('_', 1)
        require(gene in by_gene and suffix in ('RNA', 'protein'), 'REGISTERED_GENE')
        index, row = by_gene[gene]; code = row[3 if suffix == 'RNA' else 6]
        extent_code = row[5 if suffix == 'RNA' else 7]
        require(all(type(value) is int and 0 <= value < len(registry['compartments'])
                    for value in (code, extent_code)), 'REGISTRY_COMPARTMENT_CODE')
        output[reference['event']] = {'gene': gene, 'source_registry_row': index,
            'compartment': registry['compartments'][code]['id'],
            'extent_compartment': registry['compartments'][extent_code]['id'],
            'source_protein_stock': row[2] if suffix == 'protein' else None,
            'shared_stock_writers': registry['shared_stock_writers'].get(row[2], []) if suffix == 'protein' else []}
    return output


def contracts():
    return {'schema': 'birth_currency_compatibility_contract_v1', 'reference_events': 162,
        'reference_branch': 'accepted_V4_only_no_historical_PTEN_substitution',
        'primary': 'literal accepted charged_tRNA translation and nuclear RNA tasks',
        'additional_branch': 'declared native charger algebra only, not route/ATP lower-bound proof',
        'recipes': RECIPES, 'blockers': BLOCKERS, 'strict_identified_resource_terms': 0,
        'canonical_hash_encoding': 'UTF8 JSON ensure_asciiFalse sorted_keys compact plus newline',
        'full_column_encoding': '[event,task_compartment,sorted([native_id,integer]),[accounting_product,1]]',
        'reference_pointer_sources': [FIRST, ENCODING, SHARED],
        'all_parent_array_or_raw_bodies_and_file_metadata_closed': True,
        'amount_normalization_or_coupled_simulation_claimed': False}


def profile_contract():
    return {'schema': PHASE, 'maximum_code_bytes': 163840, 'maximum_result_bytes': 32768,
        'independent_saved_review_maximum_bytes': 49152, 'author_maximum_bytes': 57344,
        'root_maximum_bytes': 4096, 'profiles_maximum_bytes': 12288, 'closure_maximum_bytes': 8192,
        'result_path': RESULT, 'new_private_bytes': 0, 'limits': LIMITS}


def require_plan(plan, frozen=True):
    require(all(plan.get(key) == value for key, value in profile_contract().items())
        and plan.get('status') in ('DRAFT', 'FROZEN') and set(plan.get('input_sha256', {})) == set(INPUTS)
        and re.fullmatch('[0-9a-f]{64}', str(plan.get('metadata_contract_sha256', ''))), 'PLAN')
    if 'phase_files' in plan:
        require(plan['phase_files'] == list(PHASE_FILES), 'PHASE_FILES')
    if frozen:
        require(plan['status'] == 'FROZEN' and set(plan.get('approval_sha256', {})) == set(APPROVALS), 'APPROVAL_NAMES')


def verify_map(mapping):
    for name, checksum in mapping.items():
        path = ROOT / name
        require(not Path(name).is_absolute() and '..' not in Path(name).parts
            and not path.is_symlink() and path.is_file() and path.resolve().is_relative_to(ROOT)
            and re.fullmatch('[0-9a-f]{64}', checksum) and digest(path) == checksum, 'PUBLIC_PIN')


def selected_public_entry(receipt, name):
    entries = receipt['entries']
    if type(entries) is dict:
        return [entries[name]['bytes'], entries[name]['sha256']]
    require(type(entries) is list, 'CLOSURE_ENTRIES')
    rows = [row[1:] for row in entries if type(row) is list and len(row) == 3 and row[0] == name]
    require(len(rows) == 1, 'CLOSURE_PUBLIC_ENTRY')
    return rows[0]


def authenticate(plan):
    require(all(plan['input_sha256'].get(name) == checksum for name, checksum in FIXED_PINS.items()), 'FIXED_PINS')
    verify_map(plan['input_sha256'])
    # Locate selected public descriptors only. Never perform file I/O or stat
    # on other entry paths, which include immutable parent arrays/raw files.
    v4, kinetic = read(ROOT / V4_CLOSURE), read(ROOT / KINETIC_CLOSURE)
    require(all(v4[key] is True for key in ('preservation_passed', 'resource_feasibility_passed',
        'independent_replay_passed')) and v4['summary_sha256'] == FIXED_PINS[V4]
        and selected_public_entry(v4, V4)[1] == FIXED_PINS[V4], 'V4_CLOSURE')
    require(all(kinetic[key] is True for key in ('preservation_passed', 'source_stage_passed',
        'independent_replay_passed', 'numerical_criteria_passed'))
        and selected_public_entry(kinetic, KINETIC_RESULT)[1] == FIXED_PINS[KINETIC_RESULT], 'KINETIC_CLOSURE')
    require(read(ROOT / KINETIC_RESULT)['passed'] is True, 'KINETIC_RESULT')


def verify_approvals(plan):
    verify_map(plan['approval_sha256'])
    require(all(read(ROOT / name)['passed'] is True for name in APPROVALS), 'APPROVAL_FAILED')


def resource_forecast(policy, phase_bytes, extra, phase=PHASE):
    """Use the sealed full-reserve envelope; never inventory parent artifacts."""
    remaining = sum(row['remaining_bytes'] for row in policy['open_phases'].values())
    remaining += policy['reserved_future_output_bytes']
    require(0 <= phase_bytes + extra <= 163840
        and policy['project_upper_bound_after_remaining'] < policy['maximum_project_path_visible_bytes']
        and policy['filesystem_free_lower_bound_after_all_reserves'] >= policy['minimum_filesystem_free_bytes']
        and phase in policy['open_phases'], 'RESOURCE_ENVELOPE')
    return {'phase_bytes': phase_bytes + extra,
        'project_upper_bound': policy['project_upper_bound_after_remaining'], 'reserved_remaining_bytes': remaining,
        'project_accounting': 'sealed_full_reserves_other_closed_files_immutable_no_ancestor_inventory'}


def resources(plan, extra=0, prelaunch=False):
    policy = read(ROOT / POLICY)
    def size(names):
        return sum((ROOT / name).stat().st_size for name in names if (ROOT / name).is_file())
    amount = size(PHASE_FILES)
    require(size(AUTHOR_FILES) <= 57344 and size((SAVED_PRODUCER, PHASE_FILES[5])) <= 49152
        and size((ROOT_PRODUCER,)) <= 4096 and size((DRAFT, FINAL, *APPROVALS)) <= 12288
        and size((RESULT,)) <= 32768 and size((PHASE_FILES[-1],)) <= 8192, 'PHASE_PARTITIONS')
    report = resource_forecast(policy, amount, extra)
    memory = next(int(row.split()[1]) * 1024 for row in Path('/proc/meminfo').read_text().splitlines()
                  if row.startswith('MemAvailable:'))
    free = shutil.disk_usage(ROOT).free
    usage = resource.getrusage(resource.RUSAGE_SELF)
    require(free - report['reserved_remaining_bytes'] - extra >= policy['minimum_filesystem_free_bytes']
        and memory >= LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_maxrss * 1024 <= LIMITS['RSS_bytes']
        and usage.ru_utime + usage.ru_stime < LIMITS['CPU_seconds'], 'LIVE_RESOURCES')
    return {**report, 'MemAvailable_bytes': memory, 'filesystem_free_bytes': free}


def new_report(plan, protocol_sha):
    return {'schema': 'birth_currency_compatibility_result_v1', 'passed': False, 'failure': None, 'ledger': None,
        'protocol_sha256': protocol_sha, 'metadata_contract_sha256': plan['metadata_contract_sha256'],
        'input_sha256': plan['input_sha256'], 'approval_sha256': plan.get('approval_sha256', {}),
        'all_public_pins_unchanged_after': False, 'parent_array_or_raw_metadata_or_bodies_opened': False,
        'private_files_opened': 0, 'sequence_bodies_opened': 0, 'model_calls': 0, 'rate_calls': 0,
        'ODE_calls': 0, 'LP_calls': 0, 'HTTP_calls': 0, 'new_private_bytes': 0,
        'coupled_simulation_validated': False}


def write_result(path, report):
    payload = encoded(report)
    if len(payload) > 32768:
        candidate = report
        report = {key: candidate[key] for key in ('schema', 'protocol_sha256', 'metadata_contract_sha256',
            'input_sha256', 'approval_sha256', 'all_public_pins_unchanged_after',
            'parent_array_or_raw_metadata_or_bodies_opened', 'new_private_bytes', 'coupled_simulation_validated')}
        report.update(passed=False, failure={'code': 'RESULT_CAP'},
            candidate_bytes=len(payload), candidate_sha256=hashlib.sha256(payload).hexdigest())
        payload = encoded(report)
    require(len(payload) <= 32768, 'BOUNDED_RESULT')
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    return report


def run(protocol, expected_sha):
    started = time.monotonic(); os.umask(0o077)
    os.sched_setaffinity(0, {0}); resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (LIMITS['CPU_seconds'], LIMITS['CPU_seconds']))
    require(digest(protocol) == expected_sha, 'PROTOCOL_SHA')
    plan = read(protocol); require_plan(plan); authenticate(plan); verify_approvals(plan)
    require(contract_digest(contracts()) == plan['metadata_contract_sha256'], 'CONTRACT_SHA')
    require(not (ROOT / RESULT).exists() and not (ROOT / RESULT).is_symlink(), 'FRESH_RESULT')
    resources(plan, prelaunch=True)
    report = new_report(plan, expected_sha)
    try:
        references = prepare_references(read(ROOT / FIRST), read(ROOT / ENCODING), read(ROOT / SHARED), read(ROOT / V4))
        events = prepare_registry(read(ROOT / REGISTRY), references)
        task = source_task_contract((ROOT / PROTEIN_SOURCE).read_text(), (ROOT / RNA_SOURCE).read_text(),
            read(ROOT / PRODUCERS), (ROOT / ASSEMBLY).read_text(), (ROOT / LEGACY_ASSEMBLY).read_text())
        kinetic = source_kinetic_basis((ROOT / CORE).read_text())
        report['ledger'] = compile_ledger(references, events, task, kinetic)
        report['passed'] = report['ledger']['ledger_integrity_passed']
    except Exception as error:
        report.update(passed=False, failure={'code': 'LEDGER_FAILURE', 'exception_type': type(error).__name__,
            'detail': str(error)[:160]})
    try:
        authenticate(plan); verify_approvals(plan)
        report['all_public_pins_unchanged_after'] = True
        resources(plan, extra=len(encoded(report)))
        require(time.monotonic() - started < LIMITS['whole_wall_seconds'], 'WHOLE_WALL')
    except Exception as error:
        report.update(passed=False, final_check_failure={'code': 'FINAL_CHECK',
            'exception_type': type(error).__name__, 'detail': str(error)[:160]})
        if report['failure'] is None: report['failure'] = report['final_check_failure']
    report['elapsed_seconds'] = time.monotonic() - started
    saved = write_result(ROOT / RESULT, report)
    print(json.dumps({'passed': saved['passed'], 'result_sha256': digest(ROOT / RESULT)}))
    return saved['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True); parser.add_argument('--sha256', required=True)
    arguments = parser.parse_args()
    raise SystemExit(0 if run(ROOT / arguments.run, arguments.sha256) else 1)
