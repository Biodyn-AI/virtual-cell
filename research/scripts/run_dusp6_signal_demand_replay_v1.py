"""One-way DUSP6 request replay; imports never evaluate actual source or kinetics."""
import ast
from fractions import Fraction
import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import resource
import runpy
import shutil
import signal
import struct
import sys
import time
from types import SimpleNamespace
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PHASE = 'dusp6_signal_demand_replay_v1'
SELF = 'scripts/run_dusp6_signal_demand_replay_v1.py'
AUTHOR_FILES = (SELF,'tests/test_dusp6_signal_demand_replay_v1.py','docs/DUSP6_SIGNAL_DEMAND_REPLAY_V1_PLAN.md')
ROOT_PRODUCER = 'code_history/review_dusp6_signal_demand_replay_root_v1.py'
SAVED_PRODUCER = 'code_history/review_dusp6_signal_demand_replay_saved_v1.py'
SAVED_TEST = 'tests/test_dusp6_signal_demand_replay_saved_v1.py'
MONITOR = 'code_history/monitor_dusp6_signal_demand_replay_v1.py'
DRAFT = 'models/dusp6_signal_demand_replay_draft_v1.json'
FINAL = 'models/dusp6_signal_demand_replay_v1.json'
ROOT_REVIEW = 'results/dusp6_signal_demand_replay_root_review_v1.json'
PEER_REVIEW = 'results/dusp6_signal_demand_replay_prelaunch_review_v1.json'
RESULT = 'results/dusp6_signal_demand_replay_v1.json'
RAW = 'runs/dusp6_signal_demand_replay_v1/raw.npz'
SAVED_REVIEW = 'results/dusp6_signal_demand_replay_saved_review_v1.json'
FINDINGS = 'docs/DUSP6_SIGNAL_DEMAND_REPLAY_V1_FINDINGS.md'
CLOSURE = 'results/dusp6_signal_demand_replay_preservation_v1.json'
LAUNCH = 'runs/dusp6_signal_demand_replay_v1_launch.json'
LOG = 'runs/dusp6_signal_demand_replay_v1.log'
EXIT = 'runs/dusp6_signal_demand_replay_v1_exit.json'
PHASE_FILES = (*AUTHOR_FILES,ROOT_PRODUCER,SAVED_PRODUCER,SAVED_TEST,MONITOR,DRAFT,FINAL,
    ROOT_REVIEW,PEER_REVIEW,RESULT,RAW,SAVED_REVIEW,FINDINGS,CLOSURE,LAUNCH,LOG,EXIT)
POLICY = 'results/resource_budget_phase_v118.json'
CORE = 'src/vhcell/glycolysis_minute_reference_v1.py'
HELPER = 'scripts/run_glycolysis_minute_reference_v1.py'
BIO = 'src/vhcell/biosynthesis.py'
VOLUME_SOURCE = 'results/pten_pool_audit_v1.json'
REFERENCE_SOURCE = 'models/four_gene_resources_v1.json'
CHARGERS = 'results/first_coupling_trna_producers.json'
ENVIRONMENT = 'results/ampk_cpu_runtime_metadata_v2.json'
OVERLAY = 'results/ampk_cpu_runtime_solver_overlay_v1.json'
SOURCE_FORMAT = 'src/vhcell/three_gene_expression.py'
SOURCE_WORKER = 'scripts/run_three_gene_expression_v5.py'
SOURCE_PLAN = 'models/three_gene_expression_v5.json'
SOURCE_SUMMARY = 'runs/three_gene_expression_v5/summary.json'
SOURCE_REVIEW = 'results/three_gene_expression_saved_review_v5.json'
SOURCE_CLOSURE = 'results/three_gene_expression_v5_preservation.json'
SOURCE_RAW = 'runs/three_gene_expression_v5/raw.npz'
SOURCE_RAW_IDENTITY = {'bytes':30708,'sha256':'c6a5c4326bf3558ad72ca69c2edb7c69832a38ccb978b03620d25ce6a8b211d3'}
SOURCE_CASES = ('no_EGF','no_EGF_tight','EGF_1nM','EGF_1nM_tight')
SOURCE_TIMES = (0.,360.,720.,1800.,3600.,7200.,14400.,28800.,57600.,86400.)
ACCURACIES = ('coarse','fine')
PLACEMENTS = ('begin','end')
AA = 'ACDEFGHIKLMNPQRSTVWY'
CHAIN_ID = 'VHC_DUSP6_signal_replay_chain_c'
ROLE_STATES = {'ATP':'ATP','AMP':'AMP','PPi':'PPi_accounting','GTP':'NTP','GDP':'NDP','Pi':'Phosphate'}
QUANTITY_BASIS = 'reference_M_to_mol_per_cell_hypothesis'
BOUNDARY_BASIS = 'native_reference_recipe_token'
TARGET_VOLUME = 5.25e-12
PROTOCOL = {'method':'BDF','first_step_minutes':1e-8,'baseline_minutes':100.,'baseline_saved_points':20,
    'interval_saved_points':8,'source_seconds_per_reference_minute':60,'intervals':9,
    'source_cases':list(SOURCE_CASES),'placements':list(PLACEMENTS),'solves':164,'returned_records':1336,'jumps':144,
    'tolerances':{'coarse':{'rtol':1e-10,'atol':1e-13},'fine':{'rtol':1e-12,'atol':1e-15}}}
CRITERIA = {'state_absolute_M':1e-10,'state_relative':1e-5,'rate_absolute_M_per_min':1e-9,
    'rate_relative':1e-4,'pool_absolute_M':1e-10,'pool_relative':1e-7,'state_floor_M':0.}
LIMITS = {'CPU_seconds':240,'work_wall_seconds':300,'whole_wall_seconds':330,'RSS_bytes':536870912,
    'prelaunch_MemAvailable_bytes':7516192768,'live_MemAvailable_bytes':6442450944,'CPU_affinity':[0],'core_limit':0}
FORMAL_P = {'ATP':3,'ADP':2,'AMP':1,'Phosphate':1,'NTP':3,'NDP':2,'Phosphocreatine':1,
    'G6P':1,'F6P':1,'GAP':1,'DHAP':1,'ThreePG':1,'TwoPG':1,'PEP':1,
    'F16BP':2,'BPG':2,'F26BP':2,'NAD':2,'NADH':2,'PPi_accounting':2}
ARTIFACT_CAP = 1048576
RESULT_CAP = 57344
RAW_BOUNDS = {'complete_members':929,'receipt_bytes':32768,'recipe_bytes':65536,'driver_bytes':16384,
    'NPY_expanded_bytes':131072,'NPZ_expanded_bytes':8388608,'NPZ_compressed_bytes':1048576}

FIXED_PINS = {
    'src/vhcell/glycolysis_minute_reference_v1.py': 'a133f2634ddd0eb241efc542b1d20b9879189f399f9273f9499e7a3922652653',
    'scripts/run_glycolysis_minute_reference_v1.py': 'c55c71c59e61746f959bd4203ee724168d1e7dda82e0d465862f6ab5e2c9ee9a',
    'src/vhcell/biosynthesis.py': 'b2b2b0fb1cab21fd2621cb0aec9994aea62a806641e6b97ac891ed49e3363664',
    'results/pten_pool_audit_v1.json': 'a905d90bdc80ed25274727b51cb192bdeb24b952a611adbdd9edd5398692b691',
    'models/four_gene_resources_v1.json': '828d34e2f994a63d310d11943ebdcda889c2839c5b12f49da76097b292a3dcb1',
    'results/first_coupling_trna_producers.json': '9ee48d04df302112c725c371950883b09c78987d07c45b4385c9086004ad028f',
    'src/vhcell/resource_stock_transaction.py': '53fa70093f016ee0207b8f31f6b4a35bae44d838419c48f41c3a1fb95e023b85',
    'src/vhcell/resource_concentration_router.py': '76caf6d142eb82fd96f8d34b5bf979bcac3aa6576d590b191cbbbab2121fd697',
    'src/vhcell/__init__.py': '93c4b2327038a02172fa979c295876e569b4768899f899f4a4c99a8db99b8c6e',
    'results/resource_stock_transaction_review_v1.json': '9ae4cfa4da4a7b6b8b4bc951885f8e30536da8f387cab912987da3b0929b4848',
    'results/resource_stock_transaction_preservation_v1.json': 'dca5f78673ffeeebcfce529ef1a9908f7601c71eb810e93c1bc90faa7a55077b',
    'results/ampk_cpu_runtime_metadata_v2.json': 'f33af6b28dff43ad82930053eeed04459180a6ecd7216f9857a2f54ace176e67',
    'results/ampk_cpu_runtime_solver_overlay_v1.json': '7863f5cbe721811bcbbf10f981acb7f3a2b774cc0f60de52529b75726208ff9c',
    'requirements.lock.txt': '094803b638d67ff6f87d61eaf86d5785fd2d35d2582f1fbd7aa300145a355f14',
    'scripts/run_python.py': 'a312ad7d1c7007674ed77b3566881ad4ece5d87fc52a43ceec45ea78bc037372',
    'scripts/supervise_lm_payloads.py': '2aea1271da05b53ce41f650bdd119052041448466da5b7238a1488868e96009d',
    'results/resource_budget_phase_v118.json': '5997957f696af7137889a38fd817a655105736debc38d2af7db1b0ade6eb1d93',
    'src/vhcell/three_gene_expression.py': '1532b3bb3fefd0a34799e11221f7c51bbe6b11d741a3d060b63197d55452cc7b',
    'scripts/run_three_gene_expression_v5.py': 'e002cf0a1389b78f3387786ea80b609f8b89943ca1b43db43107bbebc8a79ee0',
    'models/three_gene_expression_v5.json': '0e639dadff095566990e9439e90cb2baf5b3ec023556e74ad3138d3ddd51be44',
    'runs/three_gene_expression_v5/summary.json': 'd90aa18d82a135014dd8f78224dd0d97f5579ed8adfcf9278f03e637b336b92a',
    'results/three_gene_expression_saved_review_v5.json': '7f954c6e6e23df22e3ce9b08ba2fcd397643502252422c0af66c6d7d352cf628',
    'results/three_gene_expression_v5_preservation.json': 'c8317d9c0759ada517716c7bf25615c10a22153d4cf3c835ab9303b4ec97b48a',
    'code_history/review_glycolysis_minute_saved_v1.py': '5650556b303fabd9088208899f9576bff2de70d6638174b1606c4e6f21d214c7',
    'data/glycolysis_v0_7_6/src/enzyme_rates.jl': '743581f2836471986243a81cfeaea5a40642d7a872106da2375b96399df4996b',
    'data/glycolysis_v0_7_6/src/model_parameters.jl': '1bb7ed565d75ab026b03b359b9b09ef19259bdf0d07f1dad4d3ac100e962546c',
    'data/glycolysis_v0_7_6/src/ODEs.jl': '0379437469a3bdd9dcf2a676bba9c0ad592627c8df89bdccea9206574147fc3c',
}
FIXED_PINS.update({
    ROOT_PRODUCER:'3949e3ea7166283a143fd8c3d6a120b28f47101f27d46028c3b7daced0ae1d78',
    MONITOR:'e3dd6845efe5d175229e7622291e46fd9b61443eb44d23855187365b3f4456f3',
    'code_history/review_pten_amount_impulse_saved_v1.py':'083a06e37b96c3179d2ff937d52ced95905846de20456e24b16ac8331e398890'})
INPUTS = (*FIXED_PINS,*AUTHOR_FILES,SAVED_PRODUCER,SAVED_TEST)


def need(condition, code):
    if not condition: raise ValueError(code)


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''): checksum.update(chunk)
    return checksum.hexdigest()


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


def shared_metadata():
    metadata, overlay = read(ENVIRONMENT), read(OVERLAY)
    need(overlay['base_receipt_sha256'] == FIXED_PINS[ENVIRONMENT], 'OVERLAY_PARENT')
    packages = {name:metadata['packages'][name] for name in ('numpy','scipy')}
    need([packages[name]['version'] for name in packages] == ['2.4.6','1.17.1']
        and all(row['mode'] == 'existing_read_only' for row in packages.values()), 'TWO_PINNED_LIBRARIES')
    return packages


def runtime_helpers():
    public_identity(HELPER,FIXED_PINS[HELPER])
    namespace = runpy.run_path(str(ROOT/HELPER),run_name='held_explicit_kinetic_helpers')
    need(namespace['PROTOCOL']['first_step_minutes'] == 1e-8, 'UNCHANGED_FIRST_STEP')
    return {name:namespace[name] for name in ('ArrayJournal','solve_segment','scaled_difference','verify_libraries')}


def integer_terms(mapping):
    need(type(mapping) is dict, 'STOICHIOMETRY_MAPPING')
    terms = {}
    for identifier, coefficient in mapping.items():
        need(type(identifier) is str and identifier and type(coefficient) in (int, float)
            and math.isfinite(coefficient) and coefficient == int(coefficient), 'INTEGER_NATIVE_TERM')
        terms[identifier] = int(coefficient)
    return terms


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


def write_new(path, payload):
    descriptor = os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(descriptor,'wb') as stream:
        need(stream.write(payload) == len(payload),'COMPLETE_WRITE'); stream.flush(); os.fsync(stream.fileno())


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


def finite_source(value, label, positive=False):
    need(type(value) is float and math.isfinite(value) and (value > 0 if positive else value >= 0), label)
    return Fraction.from_float(value)


def pool_record(pool):
    return {'species_identity':pool.species_identity, 'compartment':pool.compartment, 'quantity_basis':pool.quantity_basis}


def compile_recipe(reference, amino, currencies, inventory, *, context):
    """Pure literal native-column compilation; actual rows are runtime-only."""
    counts = reference['counts']; length = reference['length']
    need(reference['kind'] == 'protein' and reference['event'] == 'DUSP6_protein'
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


def read(name):
    def unique(pairs):
        record = {}
        for key,value in pairs:
            need(key not in record,'DUPLICATE_JSON_KEY'); record[key] = value
        return record
    return json.loads((ROOT/name).read_bytes(),object_pairs_hook=unique,
        parse_constant=lambda _: need(False,'NONFINITE_JSON'))


def source_layout():
    """Read only literal labels/time constants from the held format's syntax."""
    nodes = source_assignments(SOURCE_FORMAT)
    def strings(node):
        need(isinstance(node,(ast.Tuple,ast.List)),'LITERAL_LABEL_TUPLE')
        values = []
        for item in node.elts:
            if isinstance(item,ast.Starred):
                need(isinstance(item.value,ast.Name) and item.value.id=='SPRY2_FORMS','ONLY_LITERAL_SP_FORM_EXPANSION')
                values.extend(ast.literal_eval(nodes['SPRY2_FORMS']))
            else:
                need(isinstance(item,ast.Constant) and type(item.value) is str,'LITERAL_LABEL')
                values.append(item.value)
        return values
    events = nodes['EVENTS']; need(isinstance(events,ast.Tuple) and len(events.elts)==6,'SIX_LITERAL_EVENTS')
    records = []
    for node in events.elts:
        need(isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='BirthEvent'
            and len(node.args)==3 and not node.keywords,'LITERAL_BIRTH_EVENT')
        values = [ast.literal_eval(x) for x in node.args]
        need(all(type(value) is str for value in values),'EVENT_LABEL_STRINGS'); records.append(values)
    return {'times_seconds':list(ast.literal_eval(nodes['TIMES'])),
        'condition_labels':strings(nodes['CONDITION_NAMES']),'state_labels':strings(nodes['RETAINED_STATES']),
        'event_labels':[r[0] for r in records],'reaction_labels':[r[1] for r in records],
        'product_labels':[r[2] for r in records]}


def source_npy(payload, shape, descriptor):
    """Bounded metadata/body split; opaque bodies are not converted to numbers."""
    need(payload[:8]==b'\x93NUMPY\x01\x00' and len(payload)>=10,'SOURCE_NPY_V1')
    length = struct.unpack_from('<H',payload,8)[0]; end = 10+length
    need(0<length<=8192 and end<=len(payload) and end%16==0 and payload[end-1:end]==b'\n','SOURCE_NPY_HEADER_BOUND')
    header = ast.literal_eval(payload[10:end].decode('ascii'))
    need(type(header) is dict and set(header)=={'descr','fortran_order','shape'}
        and header['descr']==descriptor and header['fortran_order'] is False
        and type(header['shape']) is tuple and header['shape']==shape
        and all(type(value) is int and value>=0 for value in header['shape']),'SOURCE_NPY_METADATA')
    width = int(descriptor[2:]) if descriptor.startswith('|S') else {'<f8':8,'|u1':1,'<u2':2}[descriptor]
    need(len(payload)-end==math.prod(shape)*width,'SOURCE_NPY_BODY_LENGTH')
    return payload[end:]


def select_source(payload, layout, expected_identity):
    """Authenticate the whole compact packet before reading only 40 birth values."""
    need(type(payload) is bytes and len(payload)==expected_identity['bytes']
        and hashlib.sha256(payload).hexdigest()==expected_identity['sha256'],'SEALED_SOURCE_RAW')
    need(layout['times_seconds']==list(SOURCE_TIMES) and layout['condition_labels'][:4]==list(SOURCE_CASES)
        and len(layout['condition_labels'])==6 and len(layout['state_labels'])==43
        and [layout[k][3] for k in ('event_labels','reaction_labels','product_labels')]
            ==['DUSP6_protein','vTL92','MKP3'],'SOURCE_SELECTED_OWNER_GRID')
    shapes = {'states':((6,10,43),'<f8'),'births':((6,10,6),'<f8'),'rates':((6,10,6),'<f8'),
        'times':((10,),'<f8'),'condition_ids':((6,),'|u1'),'state_ids':((43,),'<u2'),'event_ids':((6,),'|u1')}
    for name in ('condition_labels','state_labels','event_labels','reaction_labels','product_labels'):
        values = layout[name]; shapes[name] = ((len(values),),'|S'+str(max(map(len,values))))
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        entries = archive.infolist()
        need(len(entries)==12 and {entry.filename for entry in entries}=={n+'.npy' for n in shapes}
            and all(entry.compress_type==zipfile.ZIP_STORED and entry.flag_bits==0
                and not entry.is_dir() and entry.file_size<=32768 for entry in entries),'SOURCE_ZIP_NAMESPACE')
        bodies = {name:source_npy(archive.read(name+'.npy'),*specification) for name,specification in shapes.items()}
    for name in ('condition_labels','state_labels','event_labels','reaction_labels','product_labels'):
        width = int(shapes[name][1][2:]); body = bodies[name]
        expected = b''.join(value.encode('ascii').ljust(width,b'\0') for value in layout[name])
        need(body==expected,'SOURCE_LABELS:'+name)
    need(bodies['condition_ids']==bytes(range(6)) and bodies['event_ids']==bytes(range(6))
        and bodies['state_ids']==struct.pack('<43H',*range(43)),'SOURCE_IDS')
    times = list(struct.unpack('<10d',bodies['times']))
    need(times==layout['times_seconds'],'SOURCE_TIMES_SECONDS')
    selected = []
    for case in range(4):
        row = [struct.unpack_from('<d',bodies['births'],((case*10+point)*6+3)*8)[0] for point in range(10)]
        need(all(math.isfinite(value) and value>=0 for value in row) and row[0]==0.,'SOURCE_SELECTED_FINITE_INITIAL_ZERO')
        selected.append(row)
    amounts = [[Fraction.from_float(row[i+1])-Fraction.from_float(row[i]) for i in range(9)] for row in selected]
    need(all(amount>=0 for row in amounts for amount in row),'NEGATIVE_SOURCE_INTERVAL_NO_CLIPPING')
    # Only the selected40 scalars cross into numerical arrays, never states,
    # rates or either excluded SPRY2-transcription-off history.
    return {'births':selected,'interval_amounts':amounts,'times_seconds':times,
        'times_minutes':[value/60 for value in times],'selected_values':40,
        'source_units':'already_converted_cumulative_mol','raw_identity':dict(expected_identity)}


def segment_labels():
    labels = []
    for accuracy in ACCURACIES:
        labels.append(accuracy+'_baseline')
        labels.extend(accuracy+'_zero_i'+str(i) for i in range(9))
        labels.extend(accuracy+'_'+case+'_'+placement+'_i'+str(i)
            for case in SOURCE_CASES for placement in PLACEMENTS for i in range(9))
    return tuple(labels)


def demand_labels():
    return tuple(accuracy+'_'+case+'_'+placement+'_i'+str(i)
        for accuracy in ACCURACIES for case in SOURCE_CASES for placement in PLACEMENTS for i in range(9))


def complete_raw_names():
    names = {'initial','source_births','source_times','shared_recipe_json','source_driver_json'}
    names.update(label+'_'+suffix for label in segment_labels() for suffix in ('times','states','rates'))
    names.update(label+'_'+suffix for label in demand_labels() for suffix in ('jump_before','jump_after','jump_receipt_json'))
    return names


def prepare_jump(recipe, *, requested, volume, state_order, concentrations, Pool, transact, context):
    """Use the requested exact interval amount, with no q0/duration reconstruction."""
    need(type(requested) is Fraction and requested>=0,'EXACT_NONNEGATIVE_INTERVAL_REQUEST')
    litres = finite_source(volume,'TARGET_VOLUME_BINARY64_POSITIVE',True)
    need(len(state_order)==len(concentrations)==28 and len(set(state_order))==28
        and set(ROLE_STATES.values())<=set(state_order),'TRACKED_STATE_ORDER')
    before = [float(value) if type(value) in (int,float) else value for value in concentrations]
    need(all(type(value) is float and math.isfinite(value) and value>=0 for value in before),'JUMP_STATE_DOMAIN')
    identifiers = {state:recipe['currencies'][role][0] for role,state in ROLE_STATES.items()}
    pools = {state:Pool(identifier,'c',QUANTITY_BASIS) for state,identifier in identifiers.items()}
    stocks = {pools[state]:Fraction.from_float(value)*litres for state,value in zip(state_order,before) if state in pools}
    source_to_pool = {identifier:pools[state] for state,identifier in identifiers.items()}; owners = {}
    for identifier,_ in recipe['net_terms']:
        if identifier in source_to_pool: continue
        pool = Pool(identifier,'c',BOUNDARY_BASIS); source_to_pool[identifier] = pool
        if identifier in recipe['free_amino_ids']: owner = 'external_amino_acid_account'
        elif identifier==recipe['currencies']['water'][0]: owner = 'external_water_account'
        elif identifier==recipe['currencies']['proton'][0]: owner = 'external_proton_account'
        elif identifier==CHAIN_ID: owner = 'unmodelled_DUSP6_product_account'
        else: raise ValueError('UNOWNED_RECIPE_RESOURCE')
        owners[pool] = owner
    signed = {source_to_pool[name]:coefficient for name,coefficient in recipe['net_terms']}
    transaction = transact(signed,stocks=stocks,requested_extent=requested,amount_basis='mol/cell',
        extent_basis='mol-event/cell',boundary_owners=owners)
    exact_after = [transaction['stocks_after'][pools[state]]/litres if state in pools else Fraction.from_float(value)
        for state,value in zip(state_order,before)]
    delta = [transaction['stock_changes'][pools[state]]/litres if state in pools else Fraction() for state in state_order]
    after = [original if change==0 else float(exact) for original,change,exact in zip(before,delta,exact_after)]
    need(all(math.isfinite(value) and value>=0 for value in after),'ROUNDED_JUMP_DOMAIN')
    rounding = [Fraction.from_float(value)-exact for value,exact in zip(after,exact_after)]
    changes = {state:transaction['stock_changes'][pool] for state,pool in pools.items()}
    need(changes['ATP']+changes['AMP']==0 and changes['NTP']+changes['NDP']==0
        and sum(FORMAL_P[state]*value for state,value in changes.items())==0,'EXACT_JUMP_MOIETIES')
    boundaries = [[pool.species_identity,str(transaction['boundary_changes'][pool])]
        for pool in sorted(owners,key=lambda pool:pool.species_identity)]
    receipt = {'schema':'dusp6_interval_jump_v1',**context,'recipe_sha256':hashlib.sha256(encoded(recipe)).hexdigest(),
        'transaction':{**{name:(str(transaction[name]) if transaction[name] is not None else None)
            for name in ('requested_extent','max_tracked_extent','applied_extent','shortfall_extent')},
            'limited':transaction['limited'],'full_requested_pulse_applied':transaction['shortfall_extent']==0,
            'limiting_tracked_states':[state for state,pool in sorted(pools.items()) if transaction['limited']
                and signed[pool]<0 and stocks[pool]/(-signed[pool])==transaction['max_tracked_extent']],
            'stocks':[{'state':state,'pool':pool_record(pool),'before':str(stocks[pool]),
                'change':str(transaction['stock_changes'][pool]),'after':str(transaction['stocks_after'][pool])}
                for state,pool in sorted(pools.items())],
            'boundary_changes_sha256':hashlib.sha256(encoded(boundaries)).hexdigest(),
            'boundary_obligations_proven':False,'physical_synthesis_completion_proven':False},
        'jump':{'state_order':list(state_order),'delta_exact':list(map(str,delta)),'rounding_error':list(map(str,rounding))},
        'exact_impulse_falsifiers_passed':True}
    need(len(encoded(receipt))<=RAW_BOUNDS['receipt_bytes'],'JUMP_RECEIPT_CAP')
    return after,receipt


def mapping_contract(free_amino_ids, currencies, state_order):
    tracked = [{'source_id':currencies[role][0],'state':state,'pool':{
        'species_identity':currencies[role][0],'compartment':'c','quantity_basis':QUANTITY_BASIS}}
        for role,state in sorted(ROLE_STATES.items())]
    boundaries = [{'source_id':identifier,'owner':'external_amino_acid_account'}
        for identifier in sorted(free_amino_ids)]
    boundaries += [{'source_id':currencies[role][0],'owner':owner} for role,owner in
        (('water','external_water_account'),('proton','external_proton_account'))]
    boundaries.append({'source_id':CHAIN_ID,'owner':'unmodelled_DUSP6_product_account'})
    return {'tracked':tracked,'boundaries':boundaries,'boundary_compartment':'c',
        'boundary_quantity_basis':BOUNDARY_BASIS,'state_order':list(state_order),
        'untouched_coordinates_are_amount_stocks':False}


def shared_recipe_document(recipe, state_order, volume):
    return {'schema':'dusp6_shared_recipe_v1','recipe':recipe,
        'mapping':mapping_contract(recipe['free_amino_ids'],recipe['currencies'],state_order),
        'target_volume_hex':volume.hex(),'target_volume_exact':str(Fraction.from_float(volume)),
        'target_volume_units':'L_per_cell_hypothesis','formal_phosphate_weights':{
            name:FORMAL_P.get(name,0) for name in state_order},
        'boundary_and_gross_tRNA_availability_proven':False,'unchanged_background_ATPase_partition_hypothesis':True}


def source_driver_document(source):
    return {'schema':'dusp6_selected_source_driver_v1','source_raw':{'path':SOURCE_RAW,**source['raw_identity']},
        'case_order':list(SOURCE_CASES),'event':'DUSP6_protein','reaction':'vTL92','product':'MKP3',
        'event_column_zero_based':3,'times_source_seconds':source['times_seconds'],
        'times_reference_minutes':source['times_minutes'],'seconds_per_minute':60,
        'amount_encoding':'Fraction.from_float(already_converted_binary64_cumulative_mol)',
        'births_hex':[[value.hex() for value in row] for row in source['births']],
        'interval_amounts':[[str(value) for value in row] for row in source['interval_amounts']],
        'additional_volume_or_nM_conversion_applied':False,'negative_interval_clipping':False,
        'source_precision_pairs':[['no_EGF','no_EGF_tight'],['EGF_1nM','EGF_1nM_tight']],
        'unseen_within_interval_history_reconstructed':False,'timing_scenarios_are_bounds':False}


def execute(np, solve, core, journal, record, recipe, source, *, volume, Pool, transact, runtime):
    """Sixteen request histories and two matched restarted zero-load controls."""
    adapter = augment_core(core); parameters = core.nominal_parameters(); parameter_identity = encoded(parameters)
    source_initial = core.nominal_initial_state()
    initial = np.asarray([source_initial[name] for name in core.STATE_NAMES]+[0.],dtype=np.float64)
    shared = shared_recipe_document(recipe,adapter.STATE_NAMES,volume)
    driver = source_driver_document(source); recipe_bytes = encoded(shared); driver_bytes = encoded(driver)
    need(len(recipe_bytes)<=RAW_BOUNDS['recipe_bytes'] and len(driver_bytes)<=RAW_BOUNDS['driver_bytes'],'SHARED_DOCUMENT_CAPS')
    shared_sha = hashlib.sha256(recipe_bytes).hexdigest()
    journal.append({'initial':initial,'source_births':np.asarray(source['births'],dtype=np.float64),
        'source_times':np.asarray(source['times_seconds'],dtype=np.float64),
        'shared_recipe_json':np.frombuffer(recipe_bytes,dtype=np.uint8),
        'source_driver_json':np.frombuffer(driver_bytes,dtype=np.uint8)})
    trajectories = {}; receipts = {}; durations = np.diff(np.asarray(source['times_minutes']))
    need(len(durations)==9 and np.isfinite(durations).all() and (durations>0).all(),'NINE_ORDERED_INTERVALS')
    baseline_grid = np.concatenate(([0.],np.geomspace(1e-5,100.,19)))
    for accuracy,tolerance in PROTOCOL['tolerances'].items():
        label = accuracy+'_baseline'
        baseline = runtime['solve_segment'](np,solve,adapter,initial,parameters,label,baseline_grid,tolerance,journal,record['segments'])
        trajectories[label] = baseline; endpoint = baseline.y[:,-1].copy()
        state = endpoint.copy()
        for interval,duration in enumerate(durations):
            label = accuracy+'_zero_i'+str(interval)
            grid = np.concatenate(([0.],np.geomspace(1e-5,float(duration),7)))
            solution = runtime['solve_segment'](np,solve,adapter,state,parameters,label,grid,tolerance,journal,record['segments'])
            trajectories[label] = solution; state = solution.y[:,-1].copy()
        for case_index,case in enumerate(SOURCE_CASES):
            for placement in PLACEMENTS:
                state = endpoint.copy()
                for interval,duration in enumerate(durations):
                    label = accuracy+'_'+case+'_'+placement+'_i'+str(interval)
                    context = {'accuracy':accuracy,'case':case,'placement':placement,'interval':interval,
                        'shared_recipe_sha256':shared_sha}
                    def jump(before):
                        after,receipt = prepare_jump(recipe,requested=source['interval_amounts'][case_index][interval],
                            volume=volume,state_order=adapter.STATE_NAMES,concentrations=[float(value) for value in before],
                            Pool=Pool,transact=transact,context=context)
                        after = np.asarray(after,dtype=np.float64); payload = encoded(receipt)
                        journal.append({label+'_jump_before':before.copy(),label+'_jump_after':after,
                            label+'_jump_receipt_json':np.frombuffer(payload,dtype=np.uint8)})
                        receipts[label] = receipt; record['jumps'].append(label)
                        return after
                    if placement=='begin': state = jump(state)
                    grid = np.concatenate(([0.],np.geomspace(1e-5,float(duration),7)))
                    solution = runtime['solve_segment'](np,solve,adapter,state,parameters,label,grid,tolerance,journal,record['segments'])
                    trajectories[label] = solution; state = solution.y[:,-1].copy()
                    if placement=='end': state = jump(state)
    need(tuple(trajectories)==segment_labels() and set(receipts)==set(demand_labels()),'COMPLETE_FIXED_SCHEDULE')
    need(encoded(parameters)==parameter_identity,'UNCHANGED_KINETIC_PARAMETERS')
    return trajectories,initial,parameters,receipts,adapter


def assess(np, core, trajectories, initial, parameters, path, receipts):
    """Gate metabolic convergence only; the other axes remain sensitivities."""
    need(tuple(trajectories)==segment_labels() and len(receipts)==144,'FULL164_ASSESSMENT')
    with np.load(path,allow_pickle=False) as archive:
        need(set(archive.files)==complete_raw_names(),'COMPLETE929_NAMESPACE')
        arrays = {name:archive[name] for name in archive.files if not name.endswith('_json')}
    def same_bits(left,right):
        return left.shape==right.shape and left.dtype==right.dtype==np.float64 and left.tobytes()==right.tobytes()
    maximum = {'states':0.,'rates':0.,'cofactor_pools':0.,'formal_phosphate':0.}
    compare = runtime_helpers()['scaled_difference']
    for label in segment_labels():
        values = arrays[label+'_states']; expected = 20 if label.endswith('_baseline') else 8
        need(values.shape==(28,expected) and values.dtype==np.float64 and np.isfinite(values).all()
            and (values>=0).all() and arrays[label+'_rates'].shape==(17,expected)
            and np.isfinite(arrays[label+'_rates']).all(),'ALL1336_RETURNED_ROWS')
        if label.startswith('coarse_'):
            other = 'fine_'+label[len('coarse_'):]
            maximum['states'] = max(maximum['states'],compare(np,values,arrays[other+'_states'],
                CRITERIA['state_absolute_M'],CRITERIA['state_relative']))
            maximum['rates'] = max(maximum['rates'],compare(np,arrays[label+'_rates'],arrays[other+'_rates'],
                CRITERIA['rate_absolute_M_per_min'],CRITERIA['rate_relative']))
    names = core.STATE_NAMES
    for accuracy in ACCURACIES:
        need(same_bits(arrays[accuracy+'_baseline_states'][:,0],initial),'FRESH_OWN_BASELINE')
        baseline = arrays[accuracy+'_baseline_states'][:,-1]
        previous = baseline
        for interval in range(9):
            label = accuracy+'_zero_i'+str(interval)
            need(same_bits(arrays[label+'_states'][:,0],previous),'MATCHED_ZERO_RESTART_CARRY')
            previous = arrays[label+'_states'][:,-1]
        for case in SOURCE_CASES:
            for placement in PLACEMENTS:
                previous = baseline
                for interval in range(9):
                    label = accuracy+'_'+case+'_'+placement+'_i'+str(interval)
                    before,after = arrays[label+'_jump_before'],arrays[label+'_jump_after']
                    if placement=='begin':
                        need(same_bits(before,previous) and same_bits(after,arrays[label+'_states'][:,0]),'BEGIN_JUMP_RESTART_CARRY')
                        previous = arrays[label+'_states'][:,-1]
                    else:
                        need(same_bits(arrays[label+'_states'][:,0],previous)
                            and same_bits(before,arrays[label+'_states'][:,-1]),'END_JUMP_RESTART_CARRY')
                        previous = after
    weights = [[int(name in group) for name in names] for group in (
        ('ATP','ADP','AMP'),('NAD','NADH'),('NTP','NDP'),('Phosphocreatine','Creatine'))]
    weights.append([FORMAL_P.get(name,0) for name in names])
    for label in segment_labels():
        values = arrays[label+'_states']
        for i,weight in enumerate(weights):
            reference = float(np.dot(weight,initial)); observed = np.asarray(weight)@values
            error = float(np.max(abs(observed-reference)/(CRITERIA['pool_absolute_M']+CRITERIA['pool_relative']*abs(reference))))
            key = 'formal_phosphate' if i==4 else 'cofactor_pools'; maximum[key] = max(maximum[key],error)
    for label in demand_labels():
        before,after = arrays[label+'_jump_before'],arrays[label+'_jump_after']
        need(before.shape==after.shape==(28,) and np.isfinite(before).all() and np.isfinite(after).all()
            and (before>=0).all() and (after>=0).all(),'EVERY_JUMP_BINARY_DOMAIN')
        for i,weight in enumerate(weights):
            reference = float(np.dot(weight,initial))
            for value in (before,after):
                error = abs(float(np.dot(weight,value))-reference)/(CRITERIA['pool_absolute_M']+CRITERIA['pool_relative']*abs(reference))
                key = 'formal_phosphate' if i==4 else 'cofactor_pools'; maximum[key] = max(maximum[key],error)
        if label.startswith('coarse_'):
            other = 'fine_'+label[len('coarse_'):]
            for suffix in ('_jump_before','_jump_after'):
                maximum['states'] = max(maximum['states'],compare(np,arrays[label+suffix],arrays[other+suffix],
                    CRITERIA['state_absolute_M'],CRITERIA['state_relative']))
    # Endpoint contrasts are comparisons of declared scenarios. Their magnitude
    # is neither a metabolic precision gate nor a bound on unknown event timing.
    atp = names.index('ATP'); endpoints = {}
    for accuracy in ACCURACIES:
        zero = arrays[accuracy+'_zero_i8_states'][:,-1]
        for case in SOURCE_CASES:
            for placement in PLACEMENTS:
                label = accuracy+'_'+case+'_'+placement+'_i8'
                endpoint = arrays[label+'_jump_after'] if placement=='end' else arrays[label+'_states'][:,-1]
                endpoints[accuracy+'_'+case+'_'+placement] = float(endpoint[atp]-zero[atp])
    return {'passed':all(math.isfinite(value) and value<=1 for value in maximum.values()),
        'returned_records':1336,'solves':164,'jumps':144,'maximum_scaled_errors':maximum,
        'ATP_final_minus_matched_zero_M':endpoints,'source_precision_is_separate_from_metabolic_precision':True,
        'source_precision_pairs':[['no_EGF','no_EGF_tight'],['EGF_1nM','EGF_1nM_tight']],
        'timing_scenarios_are_bounds':False,'unseen_within_interval_history_reconstructed':False,
        'all_returned_states_nonnegative':True,'all_jumps_exact_common_extent':True,
        'full_requested_pulse_applied':all(r['transaction']['full_requested_pulse_applied'] for r in receipts.values()),
        'limited_jumps':sum(r['transaction']['limited'] for r in receipts.values()),'steady_state_claimed':False,
        'physiological_prediction_supported':False,'boundary_or_gross_availability_proven':False}


def bounded_result(record):
    payload = encoded(record)
    if len(payload)<=RESULT_CAP: return payload
    reduced = {'schema':PHASE+'_result','passed':False,'failure':{'code':'RESULT_CAP'},
        'prior_failure':record.get('failure'),'protocol_sha256':record.get('protocol_sha256'),
        'peer_sha256':record.get('peer_sha256'),'metadata_contract_sha256':record.get('metadata_contract_sha256'),
        'input_sha256':record.get('input_sha256'),'approval_sha256':record.get('approval_sha256'),
        'raw_artifact':record.get('raw_artifact'),'completed_segments':len(record.get('segments',[])),
        'completed_jumps':len(record.get('jumps',[])),'final_check_failure':record.get('final_check_failure'),
        'complete_candidate_bytes':len(payload),'complete_candidate_sha256':hashlib.sha256(payload).hexdigest()}
    payload = encoded(reduced); need(len(payload)<=RESULT_CAP,'BOUNDED_FALSE_RESULT_CAP')
    return payload


REFERENCE_DEFINITION = {'path':REFERENCE_SOURCE,'index':3,'kind':'protein','event':'DUSP6_protein',
    'reference':'NP_001937.2','length':381,
    'sequence_sha256':'a3c4d3b475ea0a5398eb20373665b8dca4241551e22af0208ad07803377fc514'}
SOURCE_REQUEST_DEFINITION = {'source_version':'accepted_three_gene_expression_v5','raw':{'path':SOURCE_RAW,**SOURCE_RAW_IDENTITY},
    'event':'DUSP6_protein','reaction':'vTL92','product':'MKP3','event_column_zero_based':3,
    'cases':list(SOURCE_CASES),'times_source_seconds':list(SOURCE_TIMES),'selected_birth_scalars':40,
    'intervals_per_case':9,'amount_encoding':'Fraction.from_float(already_converted_binary64_cumulative_mol)',
    'additional_volume_or_nM_conversion':False,'signed_differences':True,'negative_interval_clipping':False,
    'source_amount_per_cell_interpretation_physically_certified':False}
HYPOTHESES = {'source_amount_as_mol_per_cell':True,'target_constant_5p25e_minus12_L_aqueous_volume':True,
    'free_chemical_coordinate_mapping':True,'generic_NTP_NDP_as_GTP_GDP':True,
    'initial_zero_inert_PPi_accounting':True,'unchanged_background_ATPase_partition':True,
    'boundary_or_gross_tRNA_availability_proven':False,'resource_feedback_to_expression':False,
    'within_interval_history_known':False,'timing_scenarios_are_bounds':False,
    'continuous_completion_kinetics_or_physiological_prediction':False}
CONTRAST = 'ADDITIONAL one-way signal-driven DUSP6 synthesis-equivalent interval impulses over unchanged ATPase'


def contracts():
    """Static labels, keys and accepted public library metadata; no source values."""
    names,rates = static_core_names(); amino,currencies = source_bindings()
    return {'schema':PHASE+'_contract','reference':REFERENCE_DEFINITION,'source_request_definition':SOURCE_REQUEST_DEFINITION,
        'source_layout':source_layout(),'state_order':[*names,'PPi_accounting'],'rate_order':list(rates),
        'mapping':mapping_contract([binding[0] for binding in amino.values()],currencies,[*names,'PPi_accounting']),
        'target_volume':{'binary64_value':TARGET_VOLUME,'public_origin':VOLUME_SOURCE,'pointer':'/source/cytoplasm_litre',
            'units':'L_per_cell_hypothesis','distinct_from_already_converted_source_amounts':True},
        'native_recipe_context':'Human2_Ham','product_identity':CHAIN_ID,'full20_chargers_before_cancellation':True,
        'gross_tRNA_or_unique_charger_route_proven':False,'protocol':PROTOCOL,'criteria':CRITERIA,
        'hypotheses':HYPOTHESES,'contrast':CONTRAST,'limits':LIMITS,'raw_bounds':RAW_BOUNDS,
        'read_only_reuse':shared_metadata(),'reused_driver_helpers':['ArrayJournal','solve_segment','scaled_difference','verify_libraries'],
        'reused_solve_segment_immutable_first_step_minutes':1e-8,'old_main_or_globals_rebound':False,
        'source_raw_in_public_input_walk':False,'source_states_or_rates_values_decoded':False,
        'metabolic_precision_source_precision_and_timing_are_separate':True,
        'new_native_signaling_solves':0,'new_HTTP_calls':0,'new_private_bytes':0,
        'source_model_or_nominal_kinetics_evaluated_during_metadata':False}


def profile_contract():
    return {'schema':PHASE,'maximum_code_bytes':1572864,'maximum_author_bytes':131072,
        'independent_saved_review_maximum_bytes':131072,'maximum_profiles_bytes':24576,
        'maximum_result_and_findings_bytes':65536,'maximum_result_bytes':RESULT_CAP,'maximum_findings_bytes':8192,
        'maximum_artifact_bytes':ARTIFACT_CAP,'maximum_monitor_bytes':18432,'maximum_closure_bytes':8192,
        'result_path':RESULT,'raw_path':RAW,'phase_files':list(PHASE_FILES),'limits':LIMITS,
        'protocol':PROTOCOL,'criteria':CRITERIA,'hypotheses':HYPOTHESES,'contrast':CONTRAST,
        'source_request_definition':SOURCE_REQUEST_DEFINITION,
        'metadata_contract_sha256':hashlib.sha256(encoded(contracts())).hexdigest()}


def require_plan(plan,frozen=True):
    need(plan.get('status')==('FROZEN' if frozen else 'DRAFT') and set(plan.get('input_sha256',{}))==set(INPUTS),'EXACT_PROFILE_INPUTS')
    need(all(encoded(plan.get(key))==encoded(value) for key,value in profile_contract().items()),'UNCHANGED_PROFILE_CONTRACT')
    need(all(plan['input_sha256'].get(name)==checksum for name,checksum in FIXED_PINS.items()),'FIXED_INPUT_PINS')
    need(plan.get('approval_sha256')=={} if not frozen else set(plan.get('approval_sha256',{}))=={ROOT_REVIEW,PEER_REVIEW},'APPROVAL_SET')


def authenticate(plan,libraries=False):
    for name,checksum in plan['input_sha256'].items(): public_identity(name,checksum)
    if libraries: runtime_helpers()['verify_libraries'](shared_metadata())


def verify_approvals(plan):
    for name,checksum in plan['approval_sha256'].items():
        public_identity(name,checksum); approval = read(name)
        need(approval['passed'] is True and approval['metadata_contract_sha256']==plan['metadata_contract_sha256'],'APPROVAL_BINDING')
    draft = read(DRAFT); draft_sha = digest(ROOT/DRAFT); peer,root = read(PEER_REVIEW),read(ROOT_REVIEW)
    need(draft['status']=='DRAFT' and draft['approval_sha256']=={}
        and peer['draft_sha256']==root['draft_sha256']==draft_sha
        and root['peer_sha256']==plan['approval_sha256'][PEER_REVIEW]
        and root['producer_sha256']==plan['input_sha256'][ROOT_PRODUCER],'ACYCLIC_APPROVAL_GRAPH')
    need(encoded(plan)==encoded(dict(draft,status='FROZEN',approval_sha256=plan['approval_sha256'])),'ONLY_STATUS_APPROVAL_FREEZE')


def resources(plan,extra=0,prelaunch=False):
    # Frozen global allowance already covers all controlled writers; no parent
    # array or private source is traversed/statted for project accounting.
    policy = read(POLICY); present = {name:(ROOT/name).stat().st_size for name in PHASE_FILES if (ROOT/name).is_file()}
    groups = ((AUTHOR_FILES,131072),((SAVED_PRODUCER,SAVED_TEST,SAVED_REVIEW),131072),((ROOT_PRODUCER,),8192),
        ((DRAFT,FINAL,ROOT_REVIEW,PEER_REVIEW),24576),((RESULT,FINDINGS),65536),((RAW,),1048576),
        ((CLOSURE,),8192),((MONITOR,LAUNCH,LOG,EXIT),18432))
    forecast = sum(present.values())+extra
    for names,cap in groups:
        used = sum(present.get(name,0) for name in names)
        need(used+(extra if RESULT in names else 0)<=cap,'PHASE_COMPONENT_CAP'); forecast += cap-used
    future = sum(row['remaining_bytes'] for row in policy['open_phases'].values())
    future += policy['reserved_future_output_bytes']+sum(policy['new_private_caches'].values())
    memory = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    usage = resource.getrusage(resource.RUSAGE_SELF); free = shutil.disk_usage(ROOT).free
    need(PHASE in policy['open_phases'] and forecast<=1572864
        and policy['project_upper_bound_after_remaining']<=policy['maximum_project_path_visible_bytes']
        and free-future-extra>=policy['minimum_filesystem_free_bytes']
        and memory>=LIMITS['prelaunch_MemAvailable_bytes' if prelaunch else 'live_MemAvailable_bytes']
        and usage.ru_utime+usage.ru_stime<=240 and usage.ru_maxrss*1024<=536870912,'RESOURCE_ENVELOPE')
    return {'phase_bytes':sum(present.values()),'phase_bytes_plus_pending':forecast,'reserved_remaining_bytes':future,
        'MemAvailable_bytes':memory,'free_bytes':free,'project_upper_bound':policy['project_upper_bound_after_remaining']}


def source_raw_identity():
    """Actual gate only: the sealed source array is outside metadata pin walks."""
    path = ROOT/SOURCE_RAW; item = path.lstat()
    need(not path.is_symlink() and path.resolve()==path and path.is_file() and item.st_uid==1000
        and item.st_nlink==1 and item.st_mode&0o777==0o600 and path.parent.stat().st_mode&0o777==0o700,
        'SOURCE_RAW_IDENTITY_MODE')
    observed = {'bytes':item.st_size,'sha256':digest(path)}
    need(observed==SOURCE_RAW_IDENTITY,'SOURCE_RAW_DESCRIPTOR')
    return observed


def compile_sources():
    """Actual selected amount and reference compilation, never metadata preparation."""
    plan,summary,review,closure = (read(name) for name in (SOURCE_PLAN,SOURCE_SUMMARY,SOURCE_REVIEW,SOURCE_CLOSURE))
    layout = source_layout()
    need(plan['schema']=='three_gene_expression_v5' and plan['status']=='FROZEN'
        and plan['times']==layout['times_seconds'] and [c['name'] for c in plan['conditions']]==layout['condition_labels']
        and [(e['name'],e['reaction'],e['product']) for e in plan['events']]==list(zip(
            layout['event_labels'],layout['reaction_labels'],layout['product_labels'])),'ACCEPTED_V5_LAYOUT')
    need(summary['passed'] is True and review['passed'] is True
        and summary['protocol_sha256']==review['protocol_sha256']==FIXED_PINS[SOURCE_PLAN]
        and review['summary_sha256']==FIXED_PINS[SOURCE_SUMMARY]
        and review['raw_sha256']==SOURCE_RAW_IDENTITY['sha256']
        and closure['status']=='PASSED source numerical checks'
        and closure['raw_REMOTE_ONLY']==[SOURCE_RAW,SOURCE_RAW_IDENTITY['bytes'],SOURCE_RAW_IDENTITY['sha256']],
        'ACCEPTED_V5_PUBLIC_GRAPH')
    source_before = source_raw_identity()
    source = select_source((ROOT/SOURCE_RAW).read_bytes(),layout,SOURCE_RAW_IDENTITY)
    need(source_raw_identity()==source_before,'SOURCE_RAW_UNCHANGED_AFTER_SELECTION')
    reference = read(REFERENCE_SOURCE)['references'][REFERENCE_DEFINITION['index']]
    need(all(reference[k]==REFERENCE_DEFINITION[k] for k in ('kind','event','reference','length','sequence_sha256')),
        'EXACT_CANONICAL381_REFERENCE')
    amino,currencies = source_bindings()
    recipe = compile_recipe(reference,amino,currencies,read(CHARGERS),context='Human2_Ham')
    volume_facts = read(VOLUME_SOURCE)
    need(volume_facts['passed'] is True and type(volume_facts['source']['cytoplasm_litre']) is float
        and volume_facts['source']['cytoplasm_litre'].hex()==TARGET_VOLUME.hex(),'DECLARED_TARGET_VOLUME_HYPOTHESIS')
    return recipe,source,source_before


def load_core():
    public_identity(CORE,FIXED_PINS[CORE])
    specification = importlib.util.spec_from_file_location('__held_dusp6_minute_core__',ROOT/CORE)
    module = importlib.util.module_from_spec(specification); specification.loader.exec_module(module)
    return module


def failure_record(error):
    message = str(error); safe = 0<len(message)<=180 and all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789:' for c in message)
    return {'type':type(error).__name__[:40],'code':message if safe else type(error).__name__,
        'detail_sha256':hashlib.sha256(message.encode(errors='replace')).hexdigest()}


def run(plan_sha,peer_sha):
    started = time.monotonic(); os.umask(0o077); os.sched_setaffinity(0,{0})
    resource.setrlimit(resource.RLIMIT_CORE,(0,0)); resource.setrlimit(resource.RLIMIT_CPU,(240,240))
    def expired(*_): raise TimeoutError('DUSP6_WORK_OR_WHOLE_WALL')
    signal.signal(signal.SIGALRM,expired); signal.setitimer(signal.ITIMER_REAL,max(.001,started+300-time.monotonic()))
    public_identity(FINAL,plan_sha); public_identity(PEER_REVIEW,peer_sha)
    plan = read(FINAL); require_plan(plan)
    need(plan['approval_sha256'][PEER_REVIEW]==peer_sha,'PEER_ARGUMENT_BINDING')
    need(not any((ROOT/name).exists() or (ROOT/name).is_symlink() for name in (RESULT,RAW))
        and not (ROOT/RAW).parent.exists(),'FRESH_OWNED_OUTPUTS')
    record = {'schema':PHASE+'_result','passed':False,'failure':None,'protocol_sha256':plan_sha,'peer_sha256':peer_sha,
        'metadata_contract_sha256':plan['metadata_contract_sha256'],'input_sha256':plan['input_sha256'],
        'approval_sha256':plan['approval_sha256'],'segments':[],'jumps':[],'contrast':CONTRAST,
        'new_private_bytes':0,'new_HTTP_calls':0,'new_native_signaling_solves':0,'LP_calls':0,'clipping':False,
        'continuous_birth_completion_kinetics':False,'resource_feedback_to_expression':False,'timing_scenarios_are_bounds':False,
        'steady_state_claimed':False,'parameter_adoption':False,'physiological_prediction_supported':False,
        'boundary_or_gross_availability_proven':False}
    source_before = None
    try:
        authenticate(plan,libraries=True); verify_approvals(plan); resources(plan,prelaunch=True)
        recipe,source,source_before = compile_sources()
        record['source_facts'] = {'raw':{'path':SOURCE_RAW,**source_before},'selected_values':40,
            'event':'DUSP6_protein','event_column_zero_based':3,'no_extra_volume_or_nM_conversion':True,
            'source_driver_sha256':hashlib.sha256(encoded(source_driver_document(source))).hexdigest(),
            'reference':recipe['reference'],'recipe_sha256':hashlib.sha256(encoded(recipe)).hexdigest(),
            'native_chargers_checked':20,'target_volume_binary64_hex':TARGET_VOLUME.hex(),
            'source_amounts_are_not_physically_calibrated':True}
        core = load_core(); np,scipy,solve = numerical_modules(); Pool,transact = transaction_functions()
        record['numerical_versions'] = {'numpy':np.__version__,'scipy':scipy.__version__}
        record['numerical_module_origins'] = {'numpy':np.__file__,'scipy':scipy.__file__}
        (ROOT/RAW).parent.mkdir(mode=0o700)
        runtime = runtime_helpers(); journal = runtime['ArrayJournal'](np,ROOT/RAW,maximum_bytes=ARTIFACT_CAP)
        trajectories,initial,parameters,receipts,adapter = execute(np,solve,core,journal,record,recipe,source,
            volume=TARGET_VOLUME,Pool=Pool,transact=transact,runtime=runtime)
        # Publish the same numerical values as explicit binary64 metadata. This
        # does not mutate the parameter object or the held model's defaults.
        record['nominal_parameters'] = {name:float(value) for name,value in parameters.items()}
        record['assessment'] = assess(np,adapter,trajectories,initial,parameters,ROOT/RAW,receipts)
        record['full_requested_pulse_applied'] = record['assessment']['full_requested_pulse_applied']
        record['limited_jumps'] = record['assessment']['limited_jumps']
        record['jump_receipts_sha256'] = hashlib.sha256(encoded([[name,hashlib.sha256(encoded(receipts[name])).hexdigest()]
            for name in sorted(receipts)])).hexdigest()
        need(record['assessment']['passed'],'NUMERICAL_CRITERIA')
        need(time.monotonic()-started<300,'WHOLE_WORKER_WORK_WALL')
        record['passed'] = True
    except Exception as error:
        record['passed'] = False; record['failure'] = failure_record(error)
    finally:
        # The publication allowance is anchored at entry, never a reset30s.
        signal.setitimer(signal.ITIMER_REAL,max(.001,started+330-time.monotonic()))
    if (ROOT/RAW).is_file():
        record['raw_artifact'] = {'path':RAW,'bytes':(ROOT/RAW).stat().st_size,'sha256':digest(ROOT/RAW)}
    try:
        authenticate(plan,libraries=True); verify_approvals(plan); resources(plan)
        need(source_before is not None and source_raw_identity()==source_before,'SOURCE_RAW_PRESERVED')
        record['all_input_pins_unchanged_after'] = True; record['source_raw_unchanged_after'] = True
        if 'raw_artifact' in record:
            need((ROOT/RAW).stat().st_size<=ARTIFACT_CAP and (ROOT/RAW).stat().st_uid==1000
                and (ROOT/RAW).stat().st_mode&0o777==0o600,'OWNED_RAW_CAP_MODE')
        need(time.monotonic()-started<330,'WHOLE_WORKER_WALL')
    except Exception as error:
        record['passed'] = False; record['final_check_failure'] = failure_record(error)
        if record['failure'] is None: record['failure'] = record['final_check_failure']
    record['elapsed_seconds'] = time.monotonic()-started; payload = bounded_result(record)
    try: resources(plan,extra=len(payload))
    except Exception as error:
        record['passed'] = False; record['final_publication_failure'] = failure_record(error)
        if record['failure'] is None: record['failure'] = record['final_publication_failure']
        payload = bounded_result(record)
    need(time.monotonic()-started<330,'FINAL_WHOLE_PUBLICATION_WALL')
    write_new(ROOT/RESULT,payload)
    passed = json.loads(payload)['passed']; print(json.dumps({'passed':passed,'result_sha256':digest(ROOT/RESULT)}))
    return passed


if __name__=='__main__':
    need(len(sys.argv)==3,'Use PLAN_SHA PEER_SHA')
    raise SystemExit(0 if run(*sys.argv[1:]) else 1)
