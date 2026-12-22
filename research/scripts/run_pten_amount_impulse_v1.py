"""Conditional additional PTEN amount impulse; no biological calibration defaults."""
import ast
from fractions import Fraction
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import runpy
import shutil
import signal
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
PHASE = 'pten_amount_impulse_v1'
SELF = 'scripts/run_pten_amount_impulse_v1.py'
AUTHOR_FILES = (SELF, 'tests/test_pten_amount_impulse_v1.py', 'docs/PTEN_AMOUNT_IMPULSE_V1_PLAN.md')
ROOT_PRODUCER = 'code_history/review_pten_amount_impulse_root_v1.py'
SAVED_PRODUCER = 'code_history/review_pten_amount_impulse_saved_v1.py'
SAVED_TEST = 'tests/test_pten_amount_impulse_saved_v1.py'
MONITOR = 'code_history/monitor_pten_amount_impulse_v1.py'
DRAFT = 'models/pten_amount_impulse_draft_v1.json'
FINAL = 'models/pten_amount_impulse_v1.json'
ROOT_REVIEW = 'results/pten_amount_impulse_root_review_v1.json'
PEER_REVIEW = 'results/pten_amount_impulse_prelaunch_review_v1.json'
RESULT = 'results/pten_amount_impulse_v1.json'
RAW = 'runs/pten_amount_impulse_v1/raw.npz'
SAVED_REVIEW = 'results/pten_amount_impulse_saved_review_v1.json'
FINDINGS = 'docs/PTEN_AMOUNT_IMPULSE_V1_FINDINGS.md'
CLOSURE = 'results/pten_amount_impulse_preservation_v1.json'
LAUNCH = 'runs/pten_amount_impulse_v1_launch.json'
LOG = 'runs/pten_amount_impulse_v1.log'
EXIT = 'runs/pten_amount_impulse_v1_exit.json'
PHASE_FILES = (*AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER, SAVED_TEST, MONITOR,
    DRAFT, FINAL, ROOT_REVIEW, PEER_REVIEW, RESULT, RAW, SAVED_REVIEW, FINDINGS, CLOSURE, LAUNCH, LOG, EXIT)
POLICY = 'results/resource_budget_phase_v114.json'
CORE = 'src/vhcell/glycolysis_minute_reference_v1.py'
HELPER = 'scripts/run_glycolysis_minute_reference_v1.py'
BIO = 'src/vhcell/biosynthesis.py'
Q_SOURCE = 'results/expression_events_independent_review_v1.json'
VOLUME_SOURCE = 'results/pten_pool_audit_v1.json'
REFERENCE_SOURCE = 'models/four_gene_resources_v1.json'
CHARGERS = 'results/first_coupling_trna_producers.json'
ENVIRONMENT = 'results/ampk_cpu_runtime_metadata_v2.json'
OVERLAY = 'results/ampk_cpu_runtime_solver_overlay_v1.json'
FIXED_PINS = {
    POLICY: 'e4d658d8789c7aba8cbd26e8686bd79193084fef9312a8c119625b3e035e1364',
    CORE: 'a133f2634ddd0eb241efc542b1d20b9879189f399f9273f9499e7a3922652653',
    HELPER: 'c55c71c59e61746f959bd4203ee724168d1e7dda82e0d465862f6ab5e2c9ee9a',
    BIO: 'b2b2b0fb1cab21fd2621cb0aec9994aea62a806641e6b97ac891ed49e3363664',
    Q_SOURCE: 'cd9fb0b9203835b833b2eced145de87fda203324e57402313b6400be90b7dd7d',
    VOLUME_SOURCE: 'a905d90bdc80ed25274727b51cb192bdeb24b952a611adbdd9edd5398692b691',
    REFERENCE_SOURCE: '828d34e2f994a63d310d11943ebdcda889c2839c5b12f49da76097b292a3dcb1',
    CHARGERS: '9ee48d04df302112c725c371950883b09c78987d07c45b4385c9086004ad028f',
    'scripts/run_four_gene_resources_v1.py': 'a0723c96eafc3e0bf79392c508838bf4ff97e5ae4adfef1770516b35e788dab9',
    'src/vhcell/resource_stock_transaction.py': '53fa70093f016ee0207b8f31f6b4a35bae44d838419c48f41c3a1fb95e023b85',
    'src/vhcell/resource_concentration_router.py': '76caf6d142eb82fd96f8d34b5bf979bcac3aa6576d590b191cbbbab2121fd697',
    'src/vhcell/__init__.py': '93c4b2327038a02172fa979c295876e569b4768899f899f4a4c99a8db99b8c6e',
    'results/resource_stock_transaction_review_v1.json': '9ae4cfa4da4a7b6b8b4bc951885f8e30536da8f387cab912987da3b0929b4848',
    'results/resource_stock_transaction_preservation_v1.json': 'dca5f78673ffeeebcfce529ef1a9908f7601c71eb810e93c1bc90faa7a55077b',
    ENVIRONMENT: 'f33af6b28dff43ad82930053eeed04459180a6ecd7216f9857a2f54ace176e67',
    OVERLAY: '7863f5cbe721811bcbbf10f981acb7f3a2b774cc0f60de52529b75726208ff9c',
    'requirements.lock.txt': '094803b638d67ff6f87d61eaf86d5785fd2d35d2582f1fbd7aa300145a355f14',
    'scripts/run_python.py': 'a312ad7d1c7007674ed77b3566881ad4ece5d87fc52a43ceec45ea78bc037372',
    'scripts/supervise_lm_payloads.py': '2aea1271da05b53ce41f650bdd119052041448466da5b7238a1488868e96009d'}
FIXED_PINS[MONITOR] = 'b4743249ce428aa2d37f30ddc98305cd3222dfd30f8883e13734150e1b7eea10'
FIXED_PINS.update({
    'code_history/review_glycolysis_minute_saved_v1.py':'5650556b303fabd9088208899f9576bff2de70d6638174b1606c4e6f21d214c7',
    'data/glycolysis_v0_7_6/src/enzyme_rates.jl':'743581f2836471986243a81cfeaea5a40642d7a872106da2375b96399df4996b',
    'data/glycolysis_v0_7_6/src/model_parameters.jl':'1bb7ed565d75ab026b03b359b9b09ef19259bdf0d07f1dad4d3ac100e962546c',
    'data/glycolysis_v0_7_6/src/ODEs.jl':'0379437469a3bdd9dcf2a676bba9c0ad592627c8df89bdccea9206574147fc3c'})
INPUTS = (*FIXED_PINS, *AUTHOR_FILES, ROOT_PRODUCER, SAVED_PRODUCER, SAVED_TEST)
LIMITS = {'CPU_seconds': 60, 'work_wall_seconds': 120, 'whole_wall_seconds': 150,
    'RSS_bytes': 536870912, 'prelaunch_MemAvailable_bytes': 7516192768,
    'live_MemAvailable_bytes': 6442450944, 'CPU_affinity': [0], 'core_limit': 0}
PROTOCOL = {'method': 'BDF', 'first_step_minutes': 1e-8, 'baseline_minutes': 100., 'branch_minutes': 100.,
    'baseline_saved_points': 20, 'branch_saved_points': 40, 'pulse_source_seconds': 60,
    'grid': 'zero_then_geomspace_1e-5_to_100', 'tolerances': {'coarse': {'rtol': 1e-10, 'atol': 1e-13},
    'fine': {'rtol': 1e-12, 'atol': 1e-15}}}
CRITERIA = {'state_absolute_M': 1e-10, 'state_relative': 1e-5, 'rate_absolute_M_per_min': 1e-9,
    'rate_relative': 1e-4, 'pool_absolute_M': 1e-10, 'pool_relative': 1e-7,
    'state_floor_M': 0., 'response_discrepancy_multiplier': 10.}
ROLE_STATES = {'ATP': 'ATP', 'AMP': 'AMP', 'PPi': 'PPi_accounting', 'GTP': 'NTP', 'GDP': 'NDP', 'Pi': 'Phosphate'}
CHAIN_ID = 'VHC_EIGHT_1_chain_c'
QUANTITY_BASIS = 'reference_M_to_mol_per_cell_hypothesis'
BOUNDARY_BASIS = 'native_reference_recipe_token'
FORMAL_P = {'ATP':3,'ADP':2,'AMP':1,'Phosphate':1,'NTP':3,'NDP':2,'Phosphocreatine':1,
    'G6P':1,'F6P':1,'GAP':1,'DHAP':1,'ThreePG':1,'TwoPG':1,'PEP':1,
    'F16BP':2,'BPG':2,'F26BP':2,'NAD':2,'NADH':2,'PPi_accounting':2}
AA = 'ACDEFGHIKLMNPQRSTVWY'
RESULT_CAP = 57344
FINDINGS_CAP = 8192
ARTIFACT_CAP = 131072
RAW_BOUNDS = {'receipt_bytes':65536,'NPY_expanded_bytes':131072,'NPZ_expanded_bytes':524288,
    'NPZ_compressed_bytes':131072,'complete_members':23}
IMPULSE_SUMMARY_FIELDS = ('requested_extent','max_tracked_extent','applied_extent','shortfall_extent','limited',
    'full_requested_pulse_applied','limiting_tracked_pools','compatibility_status','physical_synthesis_completion_proven')
REQUEST_DEFINITION = {'q0_source':Q_SOURCE,
    'pointer':'/native_4event_source_conformance/event_rates_mol_s/PTEN_protein',
    'q0_native_mol_per_source_second':1.764142971454512e-26,'pulse_source_seconds':60,
    'reference_aqueous_litres_per_cell_hypothesis':5.25e-12,'lumped_impulse_not_continuous_completion':True}


def need(condition, code):
    if not condition: raise ValueError(code)


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''): checksum.update(chunk)
    return checksum.hexdigest()


def read(name):
    return json.loads((ROOT/name).read_bytes())


def public_identity(name, expected):
    path = ROOT/name
    need(not Path(name).is_absolute() and '..' not in Path(name).parts and not path.is_symlink()
        and path.resolve() == path and path.is_file() and digest(path) == expected, 'PUBLIC_PIN:'+name)


def source_assignments(name):
    parsed = ast.parse((ROOT/name).read_text())
    return {node.targets[0].id:node.value for node in parsed.body if isinstance(node,ast.Assign)
        and len(node.targets) == 1 and isinstance(node.targets[0],ast.Name)}


def static_core_names():
    assignments = source_assignments(CORE)
    state = assignments['_NOMINAL_INITIAL_STATE']
    need(isinstance(state,ast.Dict) and all(isinstance(key,ast.Constant) and type(key.value) is str for key in state.keys), 'STATIC_STATE_KEYS')
    names = tuple(key.value for key in state.keys)
    rate_names = ast.literal_eval(assignments['RATE_NAMES'])
    need(len(names) == 27 and len(set(names)) == 27 and len(rate_names) == 17, 'STATIC27_17')
    return names, rate_names


def source_bindings():
    assignments = source_assignments(BIO)
    return ast.literal_eval(assignments['AA_BINDINGS']), ast.literal_eval(assignments['CURRENCIES'])


def mapping_contract(amino, currencies, state_order):
    mapped = {currencies[role][0]:state for role,state in ROLE_STATES.items()}
    tracked = [{'source_id':identifier,'state':state,'pool':{'species_identity':identifier,
        'compartment':'c','quantity_basis':QUANTITY_BASIS}} for identifier,state in sorted(mapped.items())]
    boundaries = []
    for identifier in sorted(binding[0] for binding in amino.values()):
        boundaries.append({'source_id':identifier,'pool':{'species_identity':identifier,'compartment':'c',
            'quantity_basis':BOUNDARY_BASIS},'owner':'external_amino_acid_account'})
    for identifier,owner in ((currencies['water'][0],'external_water_account'),
        (currencies['proton'][0],'external_proton_account'),(CHAIN_ID,'unmodelled_PTEN_product_account')):
        boundaries.append({'source_id':identifier,'pool':{'species_identity':identifier,'compartment':'c',
            'quantity_basis':BOUNDARY_BASIS},'owner':owner})
    return {'tracked':tracked,'boundaries':boundaries,'untouched_coordinates_are_amount_stocks':False,
        'state_order':list(state_order),'tracked_states':sorted(ROLE_STATES.values())}


def shared_metadata():
    metadata, overlay = read(ENVIRONMENT), read(OVERLAY)
    need(overlay['base_receipt_sha256'] == FIXED_PINS[ENVIRONMENT], 'OVERLAY_PARENT')
    packages = {name:metadata['packages'][name] for name in ('numpy','scipy')}
    need([packages[name]['version'] for name in packages] == ['2.4.6','1.17.1']
        and all(row['mode'] == 'existing_read_only' for row in packages.values()), 'TWO_PINNED_LIBRARIES')
    return packages


def contracts():
    """Static source keys/identities only: never compile counts or call defaults."""
    names, rates = static_core_names(); amino,currencies = source_bindings()
    return {'schema':'pten_amount_impulse_contract_v1','core_sha256':FIXED_PINS[CORE],
        'helper_sha256':FIXED_PINS[HELPER],'state_order':[*names,'PPi_accounting'],'rate_order':list(rates),
        'reference':{'path':REFERENCE_SOURCE,'index':1,'event':'PTEN_protein','reference':'NP_000305.3',
            'length':403,'sequence_sha256':'2675a6cc946076d70342977845afe793269c5987a998382100bede64d1e61b42'},
        'q_source':{'path':Q_SOURCE,'pointer':'/native_4event_source_conformance/event_rates_mol_s/PTEN_protein',
            'native_model_sha256':'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c',
            'native_law_source':VOLUME_SOURCE,'native_law_pointer':'/source/source_and_death_laws/vTL102',
            'native_law':'k104_1 * m_PTEN * (EIF4E / (k104_2 + EIF4E)) * Cytoplasm'},
        'volume_source':{'path':VOLUME_SOURCE,'pointer':'/source/cytoplasm_litre'},
        'recipe':{'context':'Human2_Ham','bindings_source':BIO,'charger_inventory':CHARGERS,
            'product_id':CHAIN_ID,'product_label_source':'scripts/run_four_gene_resources_v1.py:build_unions/EIGHT_1',
            'all20_native_columns_checked_before_cancellation':True,'universal_ATP_lower_bound_claimed':False},
        'mapping':mapping_contract(amino,currencies,(*names,'PPi_accounting')),
        'raw_bounds':RAW_BOUNDS,
        'protocol':PROTOCOL,'criteria':CRITERIA,'limits':LIMITS,'read_only_reuse':shared_metadata(),
        'formal_phosphate_weights':{name:FORMAL_P.get(name,0) for name in (*names,'PPi_accounting')},
        'verdict_policy':{'shortfall_is_valid_model_outcome':True,'full_requested_pulse_applied_requires_zero_shortfall':True,
            'boundary_or_physical_synthesis_completion_proven':False,'weak_response_is_not_numerical_failure':True},
        'units':{'concentration':'M','rates':'M/min','amount':'mol/cell','extent':'mol-event/cell',
            'delta_exact':'M','rounding_error':'M','source_float_rule':'Fraction.from_float(decoded_JSON_float)'},
        'hypotheses':{'physical_amount_per_cell_interpretation':True,'constant_5p25e_minus12_L_aqueous_volume':True,
            'free_chemical_coordinate_mapping':True,'generic_NTP_NDP_as_GTP_GDP':True,
            'PPi_initial_zero_inert_accounting_state':True,'unchanged_background_ATPase_partition':True},
        'contrast':'ADDITIONAL source-rate-held PTEN synthesis-equivalent LUMPED IMPULSE over unchanged ATPase background',
        'duration_not_continuous_completion_kinetics':True,'seconds_per_minute':60,
        'native_clock_physiologically_calibrated':False,'amount_identity_physically_certified':False,
        'parameter_or_reporter_calibration':False,'MCF10A_prediction_claimed':False,
        'actual_recipe_compiled_during_metadata':False,'nominal_rates_or_RHS_evaluated_during_metadata':False,
        'new_HTTP_or_private_bytes':0}


def profile_contract():
    return {'schema':PHASE,'maximum_code_bytes':524288,'maximum_author_bytes':65536,
        'independent_saved_review_maximum_bytes':81920,'maximum_profiles_bytes':16384,
        'maximum_result_and_findings_bytes':65536,'maximum_result_bytes':RESULT_CAP,
        'maximum_findings_bytes':FINDINGS_CAP,'maximum_artifact_bytes':ARTIFACT_CAP,
        'maximum_monitor_bytes':18432,'result_path':RESULT,'raw_path':RAW,
        'phase_files':list(PHASE_FILES),'limits':LIMITS,
        'metadata_contract_sha256':hashlib.sha256(encoded(contracts())).hexdigest()}


def require_plan(plan, frozen=True):
    need(all(encoded(plan.get(name)) == encoded(value) for name,value in profile_contract().items())
        and set(plan.get('input_sha256',{})) == set(INPUTS) and plan.get('status') in ('DRAFT','FROZEN'), 'PLAN_CONTRACT')
    contract = contracts()
    expected = {'protocol':PROTOCOL,'criteria':CRITERIA,'hypotheses':contract['hypotheses'],
        'contrast':contract['contrast'],'request_definition':REQUEST_DEFINITION}
    need(all(encoded(plan.get(name)) == encoded(value) for name,value in expected.items()), 'DECLARED_SCIENCE_CONTRACT')
    if frozen: need(plan['status'] == 'FROZEN' and set(plan['approval_sha256']) == {ROOT_REVIEW,PEER_REVIEW}, 'FROZEN_APPROVALS')


def runtime_helpers():
    public_identity(HELPER,FIXED_PINS[HELPER])
    namespace = runpy.run_path(str(ROOT/HELPER),run_name='held_explicit_kinetic_helpers')
    need(namespace['PROTOCOL']['first_step_minutes'] == 1e-8, 'UNCHANGED_FIRST_STEP')
    return {name:namespace[name] for name in ('ArrayJournal','solve_segment','scaled_difference','verify_libraries')}


def authenticate(plan, libraries=True):
    need(set(plan['input_sha256']) == set(INPUTS) and all(plan['input_sha256'][name] == checksum
        for name,checksum in FIXED_PINS.items()), 'EXACT_INPUT_MAP')
    for name,checksum in plan['input_sha256'].items(): public_identity(name,checksum)
    source = read(Q_SOURCE)
    need(source['native_model_sha256'] == contracts()['q_source']['native_model_sha256']
        and source['native_4event_source_conformance']['native_derivatives_bitwise_unchanged'] is True
        and source['native_4event_source_conformance']['no_new_biological_state_writer'] is True
        and read(VOLUME_SOURCE)['passed'] is True, 'ACCEPTED_SOURCE_FACTS')
    if libraries: runtime_helpers()['verify_libraries'](shared_metadata())


def verify_approvals(plan):
    for name,checksum in plan['approval_sha256'].items():
        public_identity(name,checksum)
        approval = read(name)
        need(approval['passed'] is True and approval['metadata_contract_sha256'] == plan['metadata_contract_sha256'], 'APPROVAL')
    draft = read(DRAFT); draft_sha = digest(ROOT/DRAFT)
    peer, root = read(PEER_REVIEW), read(ROOT_REVIEW)
    need(draft['status'] == 'DRAFT' and peer['draft_sha256'] == root['draft_sha256'] == draft_sha
        and root['peer_sha256'] == plan['approval_sha256'][PEER_REVIEW]
        and root['producer_sha256'] == plan['input_sha256'][ROOT_PRODUCER], 'ACYCLIC_DRAFT_APPROVAL_LINKS')
    expected = dict(draft,status='FROZEN',approval_sha256=plan['approval_sha256'])
    need(encoded(plan) == encoded(expected), 'ONLY_STATUS_AND_APPROVAL_FREEZE')


def resources(plan, extra=0, prelaunch=False):
    policy = read(POLICY)
    present = {name:(ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file()}
    groups = [(AUTHOR_FILES,65536),((ROOT_PRODUCER,),8192),((SAVED_PRODUCER,SAVED_TEST,SAVED_REVIEW),81920),
        ((DRAFT,FINAL,ROOT_REVIEW,PEER_REVIEW),16384),((RESULT,FINDINGS),65536),((RAW,),131072),
        ((CLOSURE,),8192),((MONITOR,LAUNCH,LOG,EXIT),18432)]
    forecast = sum(present.values())+extra
    for names,cap in groups:
        used = sum(present.get(name,0) for name in names)
        need(used <= cap,'COMPONENT_CAP')
        forecast += cap-used
    future = sum(row['remaining_bytes'] for row in policy['open_phases'].values())
    future += policy['reserved_future_output_bytes']+sum(policy['new_private_caches'].values())
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    need(PHASE in policy['open_phases'] and forecast <= 524288
        and policy['project_upper_bound_after_remaining'] <= policy['maximum_project_path_visible_bytes']
        and shutil.disk_usage(ROOT).free-future-extra >= policy['minimum_filesystem_free_bytes']
        and memory >= LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_utime+usage.ru_stime <= 60 and usage.ru_maxrss*1024 <= 536870912, 'RESOURCE_GATE')
    return {'phase_bytes':sum(present.values()),'phase_bytes_plus_pending':forecast,
        'reserved_remaining_bytes':future,'MemAvailable_bytes':memory,'free_bytes':shutil.disk_usage(ROOT).free}


def integer_terms(mapping):
    need(type(mapping) is dict, 'STOICHIOMETRY_MAPPING')
    terms = {}
    for identifier, coefficient in mapping.items():
        need(type(identifier) is str and identifier and type(coefficient) in (int, float)
            and math.isfinite(coefficient) and coefficient == int(coefficient), 'INTEGER_NATIVE_TERM')
        terms[identifier] = int(coefficient)
    return terms


def compile_recipe(reference, amino, currencies, inventory, *, context):
    """Pure literal native-column compilation; actual rows are runtime-only."""
    counts = reference['counts']; length = reference['length']
    need(reference['kind'] == 'protein' and reference['event'] == 'PTEN_protein'
        and set(counts) == set(amino) == set(AA) and type(length) is int and length >= 1
        and all(type(n) is int and n >= 0 for n in counts.values()) and sum(counts.values()) == length,
        'COMPLETE_REFERENCE_COUNTS')
    need(set(currencies) == {'ATP','AMP','PPi','GTP','GDP','Pi','water','proton'}, 'CURRENCY_ROLES')
    identities = [identifier for binding in amino.values() for identifier in binding[:3]]+[value[0] for value in currencies.values()]
    need(len(identities) == len(set(identities)) and CHAIN_ID not in identities, 'NO_LITERAL_RESOURCE_ALIASES')
    selected = [row for row in inventory['models'] if row['model'] == context]
    need(len(selected) == 1, 'UNIQUE_CONTEXT')
    rows = selected[0]['amino_acids']
    need(len(rows) == 20 and {row['aa'] for row in rows} == set(AA), 'ALL20_NATIVE_CHARGERS')
    translation = {}; chargers = []; alternatives = []; cancelled = []
    def add(mapping, identifier, coefficient): mapping[identifier] = mapping.get(identifier, 0)+coefficient
    for aa in AA:
        free, charged, empty, _ = amino[aa]
        row = next(row for row in rows if row['aa'] == aa)
        need(row['charged_id'] == charged and row['empty_id'] == empty, 'EXACT_TRNA_IDENTITIES')
        choices = [producer for producer in row['producers'] if producer.get('native_charger') is True]
        need(len(choices) == 1, 'UNIQUE_MARKED_NATIVE_CHARGER')
        producer = choices[0]
        expected = {free:-1, charged:1, empty:-1, currencies['ATP'][0]:-1,
            currencies['AMP'][0]:1, currencies['PPi'][0]:1}
        need(producer['direction'] == 'forward' and producer['boundary'] is False
            and type(producer['charged_coefficient_in_direction']) in (int,float)
            and producer['charged_coefficient_in_direction'] == 1
            and integer_terms(producer['stoichiometry']) == expected, 'FULL_NATIVE_CHARGER_NO_EXTRAS')
        n = counts[aa]
        if n: add(translation, charged, -n); add(translation, empty, n)
        chargers.append({'aa': aa, 'count': n, 'reaction': producer['reaction'], 'terms': sorted(expected.items())})
        alternatives.extend([aa, item['reaction']] for item in row['producers'] if item.get('native_charger') is not True)
        cancelled.extend(((charged,0),(empty,0)))
    gtp = 2*(length-1)
    for role, coefficient in (('GTP',-gtp),('GDP',gtp),('Pi',gtp),('water',-(gtp+1)),('proton',length+gtp)):
        if coefficient: add(translation, currencies[role][0], coefficient)
    translation[CHAIN_ID] = 1
    raw = list(sorted(translation.items()))
    for charger in chargers:
        raw.extend((identifier, charger['count']*coefficient) for identifier, coefficient in charger['terms'] if charger['count'])
    total = {}
    for identifier, coefficient in raw: add(total, identifier, coefficient)
    need(all(total.get(identifier,0) == 0 for identifier,_ in cancelled), 'EXACT_TRNA_CANCELLATION')
    return {'context': context, 'reference': {key:reference[key] for key in ('event','reference','length','sequence_sha256')},
        'counts': dict(counts), 'currencies': {key:list(value) for key,value in currencies.items()},
        'free_amino_ids': sorted(binding[0] for binding in amino.values()),
        'translation_terms': sorted(translation.items()), 'chargers': chargers, 'uncancelled_terms': raw,
        'net_terms': sorted((identifier,coefficient) for identifier,coefficient in total.items() if coefficient),
        'cancelled_tRNA_terms': sorted(cancelled), 'tRNA_cancellation_verified': True,
        'gross_tRNA_availability_proven': False, 'non_native_producer_pointers': sorted(alternatives),
        'unique_route_or_universal_ATP_lower_bound_claimed': False}


def finite_source(value, label, positive=False):
    need(type(value) is float and math.isfinite(value) and (value > 0 if positive else value >= 0), label)
    return Fraction.from_float(value)


def pool_record(pool):
    return {'species_identity':pool.species_identity, 'compartment':pool.compartment, 'quantity_basis':pool.quantity_basis}


def prepare_impulse(recipe, *, q0, volume, pulse_source_seconds, state_order, concentrations, Pool, transact):
    q = finite_source(q0, 'SOURCE_Q_BINARY64_NONNEGATIVE')
    litres = finite_source(volume, 'SOURCE_VOLUME_BINARY64_POSITIVE', True)
    need(type(pulse_source_seconds) is int and pulse_source_seconds == 60, 'FIXED60_SOURCE_SECONDS')
    need(len(state_order) == len(concentrations) and len(set(state_order)) == len(state_order)
        and set(ROLE_STATES.values()) <= set(state_order), 'COMPLETE_TRACKED_CURRENCY_MAP')
    before = [float(value) if type(value) in (int,float) else value for value in concentrations]
    need(all(type(value) is float and math.isfinite(value) and value >= 0 for value in before), 'FINITE_NONNEGATIVE_STATE')
    by_state = {state: recipe['currencies'][role][0] for role,state in ROLE_STATES.items()}
    pools = {state:Pool(identifier,'c',QUANTITY_BASIS) for state,identifier in by_state.items()}
    stocks = {pools[state]:Fraction.from_float(value)*litres for state,value in zip(state_order,before) if state in pools}
    source_to_pool = {identifier:pools[state] for state,identifier in by_state.items()}
    owners = {}
    for identifier,_ in recipe['net_terms']:
        if identifier not in source_to_pool:
            pool = Pool(identifier,'c',BOUNDARY_BASIS); source_to_pool[identifier] = pool
            if identifier in recipe['free_amino_ids']: owner = 'external_amino_acid_account'
            elif identifier == recipe['currencies']['water'][0]: owner = 'external_water_account'
            elif identifier == recipe['currencies']['proton'][0]: owner = 'external_proton_account'
            elif identifier == CHAIN_ID: owner = 'unmodelled_PTEN_product_account'
            else: raise ValueError('UNOWNED_NATIVE_RESOURCE')
            owners[pool] = owner
    signed = {source_to_pool[identifier]:coefficient for identifier,coefficient in recipe['net_terms']}
    transaction = transact(signed, stocks=stocks, requested_extent=q*pulse_source_seconds,
        amount_basis='mol/cell', extent_basis='mol-event/cell', boundary_owners=owners)
    exact_after = [transaction['stocks_after'][pools[state]]/litres if state in pools else Fraction.from_float(value)
        for state,value in zip(state_order,before)]
    delta = [transaction['stock_changes'][pools[state]]/litres if state in pools else Fraction() for state in state_order]
    after = [original if change == 0 else float(exact) for original,change,exact in zip(before,delta,exact_after)]
    need(all(math.isfinite(value) and value >= 0 for value in after), 'ROUNDED_IMPULSE_DOMAIN')
    rounding = [Fraction.from_float(value)-exact for value,exact in zip(after,exact_after)]
    changes = {state:transaction['stock_changes'][pool] for state,pool in pools.items()}
    need(sum(changes.get(state,Fraction()) for state in ('ATP','ADP','AMP')) == 0
        and changes['NTP']+changes['NDP'] == 0
        and 3*changes['ATP']+2*changes.get('ADP',Fraction())+changes['AMP']+changes['Phosphate']
            +3*changes['NTP']+2*changes['NDP']+2*changes['PPi_accounting'] == 0, 'EXACT_JUMP_MOIETIES')
    amount_rows = [{'state':state,'pool':pool_record(pools[state]), 'before':str(stocks[pools[state]]),
        'change':str(transaction['stock_changes'][pools[state]]),'after':str(transaction['stocks_after'][pools[state]])}
        for state in state_order if state in pools]
    boundary_rows = [{'pool':pool_record(pool),'owner':owner,'change':str(transaction['boundary_changes'][pool])}
        for pool,owner in sorted(owners.items(),key=lambda item:item[0].species_identity)]
    limiters = [{'state':state,'pool':pool_record(pools[state])} for state in state_order
        if state in pools and transaction['limited'] and signed.get(pools[state],0) < 0
        and stocks[pools[state]]/(-signed[pools[state]]) == transaction['max_tracked_extent']]
    receipt = {'schema':'pten_amount_impulse_receipt_v1','source':{'q0_path':Q_SOURCE,
        'q0_pointer':'/native_4event_source_conformance/event_rates_mol_s/PTEN_protein',
        'q0_binary64_hex':q0.hex(),'q0_exact':str(q),'volume_path':VOLUME_SOURCE,'volume_pointer':'/source/cytoplasm_litre',
        'volume_binary64_hex':volume.hex(),'volume_exact':str(litres),'pulse_source_seconds':'60'},
        'reference':recipe['reference'],'recipe':recipe,'transaction':{
            'amount_basis':'mol/cell','extent_basis':'mol-event/cell',
            **{name:(str(transaction[name]) if transaction[name] is not None else None) for name in
                ('requested_extent','max_tracked_extent','applied_extent','shortfall_extent')},
            'limited':transaction['limited'],'stocks':amount_rows,'boundaries':boundary_rows,'boundary_obligations_proven':False,
            'full_requested_pulse_applied':transaction['shortfall_extent'] == 0,'limiting_tracked_pools':limiters,
            'compatibility_status':'availability_limited_tracked_stocks' if transaction['limited'] else 'full_requested_amount_applied_under_declared_boundaries',
            'physical_synthesis_completion_proven':False},
        'jump':{'state_order':list(state_order),'concentrations_before_hex':[value.hex() for value in before],
            'concentrations_after_exact':list(map(str,exact_after)),'concentrations_after_hex':[value.hex() for value in after],
            'delta_exact':list(map(str,delta)),'rounding_error':list(map(str,rounding))},
        'exact_impulse_falsifiers_passed':True,'additional_counterfactual_lumped_impulse':True}
    return after, receipt


def augment_core(core):
    names = (*core.STATE_NAMES,'PPi_accounting')
    def selected(state):
        need(set(state) == set(names) and type(state['PPi_accounting']) in (int,float)
            and math.isfinite(state['PPi_accounting']) and state['PPi_accounting'] >= 0, 'PPi_ACCOUNTING_DOMAIN')
        return {name:state[name] for name in core.STATE_NAMES}
    def rhs(state, parameters):
        return {**core.rhs_minutes(selected(state),parameters),'PPi_accounting':0.}
    def rates(state, parameters): return core.rates(selected(state),parameters)
    return SimpleNamespace(STATE_NAMES=names,RATE_NAMES=core.RATE_NAMES,rhs_minutes=rhs,rates=rates)


def execute(np, solve, core, journal, record, recipe, *, q0, volume, Pool, transact, runtime):
    adapter = augment_core(core); parameters = core.nominal_parameters()
    source_initial = core.nominal_initial_state()
    initial = np.asarray([source_initial[name] for name in core.STATE_NAMES]+[0.],dtype=np.float64)
    journal.append({'initial':initial})
    baseline_grid = np.concatenate(([0.],np.geomspace(1e-5,100.,19)))
    branch_grid = np.concatenate(([0.],np.geomspace(1e-5,100.,39)))
    trajectories = {}; receipts = {}
    for accuracy,tolerance in PROTOCOL['tolerances'].items():
        baseline = runtime['solve_segment'](np,solve,adapter,initial,parameters,accuracy+'_baseline',baseline_grid,
            tolerance,journal,record['segments'])
        endpoint = baseline.y[:,-1].copy()
        on, receipt = prepare_impulse(recipe,q0=q0,volume=volume,pulse_source_seconds=60,
            state_order=adapter.STATE_NAMES,concentrations=[float(value) for value in endpoint],Pool=Pool,transact=transact)
        on = np.asarray(on,dtype=np.float64); receipts[accuracy] = receipt
        payload = encoded(receipt)
        journal.append({accuracy+'_impulse_initial':on,
            accuracy+'_impulse_receipt_json':np.frombuffer(payload,dtype=np.uint8)})
        record.setdefault('raw_receipts',{})[accuracy] = {'member':accuracy+'_impulse_receipt_json',
            'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}
        record.setdefault('impulses',{})[accuracy] = {name:receipt['transaction'][name] for name in IMPULSE_SUMMARY_FIELDS}
        need(len(payload) <= RAW_BOUNDS['receipt_bytes'], 'COMPLETE_RECEIPT_CAP')
        trajectories[accuracy+'_baseline'] = baseline.y
        for branch,start in (('off',endpoint),('on',on)):
            solution = runtime['solve_segment'](np,solve,adapter,start,parameters,accuracy+'_'+branch,branch_grid,
                tolerance,journal,record['segments'])
            trajectories[accuracy+'_'+branch] = solution.y
    return trajectories, initial, parameters, receipts, adapter


def scaled_difference(np, left, right, absolute, relative):
    need(left.shape == right.shape and np.isfinite(left).all() and np.isfinite(right).all(), 'FINITE_COMPARISON')
    return float(np.max(abs(left-right)/(absolute+relative*np.maximum(abs(left),abs(right)))))


def assess(np, core, trajectories, initial, parameters, path, receipts):
    maxima = dict.fromkeys(('states','rates','pools','formal_phosphate'),0.)
    groups = (('ATP','ADP','AMP'),('NAD','NADH'),('NTP','NDP'),('Phosphocreatine','Creatine'))
    weights = np.asarray([[int(name in group) for name in core.STATE_NAMES] for group in groups])
    phosphate = np.asarray([FORMAL_P.get(name,0) for name in core.STATE_NAMES])
    origin = weights@initial; p_origin = phosphate@initial; diagnostics = {}
    def same_bits(left,right):
        return np.array_equal(np.asarray(left,dtype=np.float64).view(np.uint64),np.asarray(right,dtype=np.float64).view(np.uint64))
    with np.load(path,allow_pickle=False) as saved:
        for phase in ('baseline','off','on'):
            maxima['states'] = max(maxima['states'],scaled_difference(np,trajectories['coarse_'+phase],
                trajectories['fine_'+phase],CRITERIA['state_absolute_M'],CRITERIA['state_relative']))
            maxima['rates'] = max(maxima['rates'],scaled_difference(np,saved['coarse_'+phase+'_rates'],
                saved['fine_'+phase+'_rates'],CRITERIA['rate_absolute_M_per_min'],CRITERIA['rate_relative']))
        for label,states in trajectories.items():
            need(states.dtype == np.float64 and states.ndim == 2 and states.shape[0] == len(core.STATE_NAMES)
                and np.isfinite(states).all() and (states >= 0).all(), 'RETURNED_DOMAIN')
            maxima['pools'] = max(maxima['pools'],float(np.max(abs(weights@states-origin[:,None])/
                (CRITERIA['pool_absolute_M']+CRITERIA['pool_relative']*abs(origin[:,None])))))
            maxima['formal_phosphate'] = max(maxima['formal_phosphate'],float(np.max(abs(phosphate@states-p_origin)/
                (CRITERIA['pool_absolute_M']+CRITERIA['pool_relative']*abs(p_origin)))))
            need(saved[label+'_rates'].shape == (len(core.RATE_NAMES),states.shape[1])
                and np.isfinite(saved[label+'_rates']).all(), 'COMPLETE_RATE_COLUMNS')
        for accuracy in PROTOCOL['tolerances']:
            baseline = trajectories[accuracy+'_baseline']; endpoint = baseline[:,-1]
            expected_on = np.asarray([float.fromhex(value) for value in receipts[accuracy]['jump']['concentrations_after_hex']],dtype=np.float64)
            need(same_bits(baseline[:,0],initial) and same_bits(trajectories[accuracy+'_off'][:,0],endpoint)
                and same_bits(trajectories[accuracy+'_on'][:,0],expected_on), 'EXACT_BASELINE_AND_IMPULSE_CARRY')
            need(receipts[accuracy]['exact_impulse_falsifiers_passed'] is True, 'EXACT_AMOUNT_FALSIFIERS')
            state = {name:float(value) for name,value in zip(core.STATE_NAMES,endpoint)}
            diagnostics[accuracy] = {'baseline_terminal_max_abs_RHS_M_per_min':max(map(abs,core.rhs_minutes(state,parameters).values())),
                'steady_state_claimed':False}
    rows = sum(states.shape[1] for states in trajectories.values()); need(rows == 200, 'REGISTERED200_RECORDS')
    index = core.STATE_NAMES.index('ATP')
    coarse = trajectories['coarse_on'][index,1:]-trajectories['coarse_off'][index,1:]
    fine = trajectories['fine_on'][index,1:]-trajectories['fine_off'][index,1:]
    signal_size = float(np.max(abs(fine))); discrepancy = float(np.max(abs(fine-coarse)))
    rounding = sum(abs(float(Fraction(receipts[accuracy]['jump']['rounding_error'][index]))) for accuracy in PROTOCOL['tolerances'])
    threshold = CRITERIA['response_discrepancy_multiplier']*(discrepancy+rounding)
    return {'passed':all(math.isfinite(value) and value <= 1 for value in maxima.values()),
        'maximum_scaled_errors':maxima,'returned_records':rows,'all_returned_states_nonnegative':True,
        'own_baseline_carryover_exact':True,'exact_impulse_falsifiers_passed':True,'baseline_diagnostics':diagnostics,
        'response_resolution':{'coordinate':'ATP','positive_branch_times_only':True,
            'maximum_absolute_on_minus_off_M':signal_size,'maximum_cross_tolerance_discrepancy_M':discrepancy,
            'rounding_uncertainty_M':rounding,'registered_comparison_threshold_M':threshold,
            'classification':'resolved_under_empirical_tolerance_comparison' if signal_size > threshold else 'weak_or_unresolved',
            'certified_global_error_bound':False,'physiological_prediction_supported':False}}


def failure_record(code, error):
    message = str(error).encode('utf-8',errors='replace')
    return {'code':code,'exception_type':type(error).__name__,
        'message':message[:256].decode('utf-8',errors='ignore'),'message_sha256':hashlib.sha256(message).hexdigest()}


def fail(record, code, error, field='failure'):
    diagnostic = failure_record(code,error)
    if field != 'failure': record[field] = diagnostic
    if record.get('failure') is None: record['failure'] = diagnostic
    record['passed'] = False


def bounded_result(record):
    candidate = encoded(record)
    if len(candidate) <= RESULT_CAP: return candidate
    reduced = {'schema':PHASE+'_result','passed':False,'failure':{'code':'RESULT_CAP'},
        'prior_failure':record.get('failure'),'protocol_sha256':record.get('protocol_sha256'),
        'peer_sha256':record.get('peer_sha256'),'metadata_contract_sha256':record.get('metadata_contract_sha256'),
        'input_sha256':record.get('input_sha256'),'approval_sha256':record.get('approval_sha256'),
        'raw_artifact':record.get('raw_artifact'),'raw_receipts':record.get('raw_receipts'),
        'impulses':record.get('impulses'),'final_check_failure':record.get('final_check_failure'),
        'complete_candidate_bytes':len(candidate),'complete_candidate_sha256':hashlib.sha256(candidate).hexdigest()}
    payload = encoded(reduced); need(len(payload) <= RESULT_CAP,'BOUNDED_RESULT_CAP')
    return payload


def write_new(path, payload):
    descriptor = os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(descriptor,'wb') as stream:
        need(stream.write(payload) == len(payload),'COMPLETE_WRITE'); stream.flush(); os.fsync(stream.fileno())


def compile_sources():
    """Actual source selection and native-column assembly: frozen runtime only."""
    source = read(Q_SOURCE); volume_source = read(VOLUME_SOURCE)
    q0 = source['native_4event_source_conformance']['event_rates_mol_s']['PTEN_protein']
    volume = volume_source['source']['cytoplasm_litre']
    finite_source(q0,'SOURCE_Q',False); finite_source(volume,'SOURCE_VOLUME',True)
    need(volume_source['source']['source_and_death_laws']['vTL102'] == contracts()['q_source']['native_law'], 'EXACT_NATIVE_RATE_LAW')
    references = read(REFERENCE_SOURCE)['references']
    reference = references[1]
    expected = contracts()['reference']
    need(all(reference[name] == expected[name] for name in ('event','reference','length','sequence_sha256')), 'V4_CANONICAL403_ONLY')
    amino,currencies = source_bindings()
    recipe = compile_recipe(reference,amino,currencies,read(CHARGERS),context='Human2_Ham')
    return recipe,q0,volume


def load_core():
    public_identity(CORE,FIXED_PINS[CORE])
    specification = importlib.util.spec_from_file_location('held_pten_impulse_reference_core',ROOT/CORE)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def numerical_modules():
    """Normal registered venv imports; RECORDs are verified before and after."""
    packages = shared_metadata()
    np = importlib.import_module('numpy'); scipy = importlib.import_module('scipy')
    solve = importlib.import_module('scipy.integrate').solve_ivp
    for name,module in (('numpy',np),('scipy',scipy)):
        need(module.__version__ == packages[name]['version'] and Path(module.__file__).resolve().is_relative_to(
            (Path(packages[name]['site_root'])/name).resolve()), 'IMPORTED_LIBRARY_IDENTITY')
    return np,scipy,solve


def transaction_functions():
    # The three project files are separately pinned; package initialization is a
    # docstring only. No process/module globals in a held helper are rebound.
    sys.path.insert(0,str(ROOT/'src'))
    module = importlib.import_module('vhcell.resource_stock_transaction')
    router = importlib.import_module('vhcell.resource_concentration_router')
    need(Path(module.__file__).resolve() == ROOT/'src/vhcell/resource_stock_transaction.py'
        and Path(router.__file__).resolve() == ROOT/'src/vhcell/resource_concentration_router.py', 'PURE_MODULE_ORIGINS')
    return router.Pool,module.transact_event


def run(plan_sha, peer_sha):
    started = time.monotonic(); os.umask(0o077); os.sched_setaffinity(0,{0})
    resource.setrlimit(resource.RLIMIT_CORE,(0,0)); resource.setrlimit(resource.RLIMIT_CPU,(60,60))
    def expired(*_): raise TimeoutError('PTEN_IMPULSE_WORK_OR_WHOLE_WALL')
    signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,max(.001,started+120-time.monotonic()))
    public_identity(FINAL,plan_sha); public_identity(PEER_REVIEW,peer_sha)
    plan = read(FINAL); require_plan(plan)
    need(plan['approval_sha256'][PEER_REVIEW] == peer_sha,'PEER_ARGUMENT_BINDING')
    need(not any((ROOT/name).exists() or (ROOT/name).is_symlink() for name in (RESULT,RAW))
        and not (ROOT/RAW).parent.exists(),'FRESH_OUTPUTS')
    record = {'schema':PHASE+'_result','passed':False,'failure':None,
        'protocol_sha256':plan_sha,'peer_sha256':peer_sha,'metadata_contract_sha256':plan['metadata_contract_sha256'],
        'input_sha256':plan['input_sha256'],'approval_sha256':plan['approval_sha256'],'segments':[],
        'contrast':contracts()['contrast'],'pulse_source_seconds':60,'new_private_bytes':0,'new_HTTP_calls':0,
        'LP_calls':0,'clipping':False,'steady_state_claimed':False,'physiological_prediction_supported':False,
        'parameter_adoption':False,'continuous_birth_completion_kinetics':False,'boundary_or_gross_availability_proven':False}
    try:
        authenticate(plan); verify_approvals(plan); resources(plan,prelaunch=True)
        recipe,q0,volume = compile_sources()
        need(q0.hex() == float(plan['request_definition']['q0_native_mol_per_source_second']).hex()
            and volume.hex() == float(plan['request_definition']['reference_aqueous_litres_per_cell_hypothesis']).hex(), 'FROZEN_SOURCE_VALUES')
        record['source_facts'] = {'q0_binary64_hex':q0.hex(),'volume_binary64_hex':volume.hex(),
            'reference':recipe['reference'],'recipe_sha256':hashlib.sha256(encoded(recipe)).hexdigest(),
            'native_chargers_checked':20,'gross_tRNA_availability_proven':False,
            'universal_ATP_lower_bound_claimed':False}
        core = load_core(); np,scipy,solve = numerical_modules(); Pool,transact = transaction_functions()
        record['numerical_versions'] = {'numpy':np.__version__,'scipy':scipy.__version__}
        record['numerical_module_origins'] = {'numpy':np.__file__,'scipy':scipy.__file__}
        (ROOT/RAW).parent.mkdir(mode=0o700)
        runtime = runtime_helpers(); journal = runtime['ArrayJournal'](np,ROOT/RAW,maximum_bytes=ARTIFACT_CAP)
        trajectories,initial,parameters,receipts,adapter = execute(np,solve,core,journal,record,recipe,q0=q0,volume=volume,
            Pool=Pool,transact=transact,runtime=runtime)
        record['nominal_parameters'] = parameters
        record['raw_receipts'] = {accuracy:{'member':accuracy+'_impulse_receipt_json','bytes':len(encoded(receipt)),
            'sha256':hashlib.sha256(encoded(receipt)).hexdigest()} for accuracy,receipt in receipts.items()}
        record['impulses'] = {accuracy:{name:receipt['transaction'][name] for name in IMPULSE_SUMMARY_FIELDS} for accuracy,receipt in receipts.items()}
        record['assessment'] = assess(np,adapter,trajectories,initial,parameters,ROOT/RAW,receipts)
        need(record['assessment']['passed'],'NUMERICAL_CRITERIA')
        record['full_requested_pulse_applied'] = all(receipt['transaction']['full_requested_pulse_applied'] for receipt in receipts.values())
        need(time.monotonic()-started < 120,'WHOLE_WORK_DEADLINE')
        record['passed'] = True
    except Exception as error:
        fail(record,'PTEN_IMPULSE_RUN_FAILURE',error)
    # Reserve the remaining original whole deadline before fallible cleanup.
    signal.setitimer(signal.ITIMER_REAL,max(.001,started+150-time.monotonic()))
    try:
        if (ROOT/RAW).is_file():
            record['raw_artifact'] = {'path':RAW,'bytes':(ROOT/RAW).stat().st_size,'sha256':digest(ROOT/RAW)}
    except Exception as error:
        fail(record,'RAW_ARTIFACT_BINDING_FAILURE',error,field='raw_artifact_failure')
    try:
        authenticate(plan); verify_approvals(plan); public_identity(FINAL,plan_sha); public_identity(PEER_REVIEW,peer_sha)
        resources(plan); need(time.monotonic()-started < 150,'WHOLE_WORKER_WALL')
        record['all_input_pins_unchanged_after'] = True
    except Exception as error:
        fail(record,'FINAL_CHECK_FAILURE',error,field='final_check_failure')
    record['elapsed_seconds'] = time.monotonic()-started
    publication = bounded_result(record); write_new(ROOT/RESULT,publication)
    passed = json.loads(publication)['passed']
    print(json.dumps({'passed':passed,'result_sha256':hashlib.sha256(publication).hexdigest()}))
    return passed


if __name__ == '__main__':
    need(len(sys.argv) == 3,'Use PLAN_SHA PEER_SHA')
    raise SystemExit(0 if run(*sys.argv[1:]) else 1)
