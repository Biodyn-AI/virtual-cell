"""Prepare or check one unchanged SRSF6 CME construction/save; never simulate.

Preparation authenticates existing files only. The native worker is inaccessible
without a separately frozen construction-only protocol and accepted CME gate.
"""
import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
import warnings

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'artifacts/isosplicer_source_v1/model/isosplicer.py'
SOURCE_SHA = 'b23eb6bf91966e28e660db0955b1bfbea760a5a6c6ba919e7b4bcd33f25774d2'
DRY = 'results/isosplicer_dry_v1.json'
DRY_SHA = '3f0d37f3143faf7c98b8f9920702162abf73bfda477d21bc0c7d01e005182850'
COMPAT = 'models/isosplicer_lm_pylm_compat_protocol_v2.json'
COMPAT_RESULT = 'results/isosplicer_lm_pylm_compat_v2.json'
COMPAT_EXIT = 'results/isosplicer_lm_pylm_compat_v2_exit.json'
WORKBOOK = '/run/user/1000/vhcell-isosplicer-xlsx-v1/SRSF6.xlsx'
WORKBOOK_SHA = '23bad97728dbdd8c59aacb41dd8c71f59c8fbbaa664fe572ff1fed3e7a308167'
FUNCTIONS = {'setSimVars', 'initSim', 'getGeneData', 'getIsoforms', 'getSpliceSiteIdx',
             'getAllowedSplicePairs', 'trscRxns', 'splicingRxnsUniform', 'index_to_letter'}
LIMITS = {'CPU_count': 1, 'aggregate_CPU_seconds': 30, 'whole_external_wall_seconds': 65,
          'worker_CPU_seconds': 15, 'per_process_AS_bytes': 1024**3,
          'aggregate_owned_RSS_bytes': 1024**3, 'new_private_bytes': 2*1024**2,
          'private_engine_receipt_bytes': 512*1024,
          'combined_candidate_bytes': 384*1024**2, 'durable_job_bytes': 131072,
          'minimum_MemAvailable_bytes': 6*1024**3, 'minimum_filesystem_free_bytes': 1024**3}
INPUTS = [SOURCE, DRY, COMPAT, COMPAT_RESULT, COMPAT_EXIT,
          'results/isosplicer_dry_saved_independent_review_v1.json',
          'results/isosplicer_lm_pylm_compat_saved_independent_review_v2.json',
          'results/isosplicer_xlsx_saved_independent_review_v1.json',
          'results/isosplicer_gene_readiness_v1.json',
          'models/isosplicer_lm_payload_stage_protocol_v1.json',
          'results/isosplicer_lm_payload_stage_v1.json',
          'src/vhcell/isosplicer_native.py', 'tests/test_isosplicer_native.py',
          'src/vhcell/isosplicer_dry.py', 'scripts/reproduce_isosplicer_native_construction.py',
          'tests/test_isosplicer_native_run.py', 'scripts/reproduce_lm_pylm_compat_v2.py',
          'scripts/observe_lm_mappings_v2.py', 'scripts/reproduce_lm_conformance.py',
          'scripts/supervise_lm_payloads.py', 'results/resource_budget_phase_v4.json',
          'src/vhcell/__init__.py', 'requirements.lock.txt',
          'models/isosplicer_native_construction_draft_v1.json',
          'models/isosplicer_native_construction_draft_v2.json',
          'models/isosplicer_native_construction_draft_v3.json',
          'code_history/isosplicer_native_preparation_v2_reproduce_isosplicer_native_construction.py',
          'code_history/isosplicer_native_preparation_v3_reproduce_isosplicer_native_construction.py',
          'code_history/isosplicer_native_preparation_v3_test_isosplicer_native_run.py',
          'results/isosplicer_native_preparation_preservation_v1.json']


def sha(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for body in iter(lambda: handle.read(65536), b''): checksum.update(body)
    return checksum.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def load(name):
    spec = importlib.util.spec_from_file_location('construction_'+Path(name).stem, ROOT/name)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def tree_receipt(path):
    """Authenticate complete borrowed package membership without copying it."""
    path = Path(path)
    if path.is_symlink() or not path.is_dir(): raise ValueError('Literal borrowed package directory required')
    checksum = hashlib.sha256(); count = total = 0
    for entry in sorted(path.rglob('*')):
        if entry.is_symlink(): raise ValueError('Unregistered link inside borrowed runtime tree')
        if not entry.is_file(): continue
        size = entry.stat().st_size; count += 1; total += size
        if count > 8192 or total > 512*1024**2: raise ValueError('Borrowed runtime inventory cap')
        row = [str(entry.relative_to(path)), size, sha(entry)]
        checksum.update((json.dumps(row, separators=(',', ':'))+'\n').encode())
    return {'files': count, 'bytes': total, 'SHA256': checksum.hexdigest()}


def check_compatibility(result, exit_, protocol, result_sha, protocol_sha):
    if (result.get('passed') is not True or result.get('source_or_native_library_patches') is not False
            or result.get('human_gene_or_cell_model_executed') is not False
            or result.get('protocol_SHA256') != protocol_sha or exit_.get('passed') is not True
            or exit_.get('controller_returncode') != 0 or exit_.get('result_SHA256') != result_sha
            or protocol.get('schema') != 'vhcell.pylm_mixed_hdf5_preparation.v2'
            or protocol.get('status') != 'FROZEN_ROOT_REVIEWED'):
        raise ValueError('Accepted new genuine CME compatibility result/exit/protocol required')


def validate_plan(plan):
    if (plan.get('schema') != 'vhcell.isosplicer_native_construction.v1'
            or plan.get('status') != 'FROZEN_ROOT_REVIEWED'
            or plan.get('action') != 'source_AST_genuine_CME_construction_and_save_only'
            or plan.get('native_construction_and_save_authorized') is not True
            or plan.get('SSA_authorized') is not False or plan.get('PYTHONHASHSEED') != '0'
            or plan.get('source_sha256') != SOURCE_SHA or plan.get('dry_sha256') != DRY_SHA
            or plan.get('selected_source_functions') != sorted(FUNCTIONS) or plan.get('limits') != LIMITS
            or plan.get('expected_dimensions') != {'species': 75, 'reactions': 82}):
        raise ValueError('Separate frozen construction/save-only protocol required')


def check_module_origins(modules, plan, compat):
    """Version strings alone cannot identify borrowed or archive-loaded code."""
    for name in ['numpy', 'pandas']:
        roots = [Path(p) for p in plan['borrowed_runtime_trees'] if Path(p).name == name]
        if len(roots) != 1 or not Path(modules[name].__file__).resolve().is_relative_to(roots[0].resolve()):
            raise ValueError('Unregistered borrowed package origin: '+name)
    if not Path(modules['h5py'].__file__).resolve().is_relative_to(Path(compat['reader_import_path']).resolve()):
        raise ValueError('Unregistered validated reader origin')
    for name, archive_name in [('openpyxl', 'wheel_openpyxl.wheel'), ('et_xmlfile', 'wheel_et-xmlfile.wheel')]:
        archives = [p for p in plan['XLSX_archives'] if Path(p).name == archive_name]
        if len(archives) != 1 or not str(modules[name].__file__).startswith(archives[0]+'/'+name+'/'):
            raise ValueError('Unregistered XLSX wheel origin: '+name)


def authenticate(plan):
    if not set(INPUTS) <= set(plan['input_sha256']): raise ValueError('Complete construction input pins required')
    for name, checksum in plan['input_sha256'].items():
        if sha(ROOT/name) != checksum: raise ValueError('Construction input changed: '+name)
    check_compatibility(read(ROOT/COMPAT_RESULT), read(ROOT/COMPAT_EXIT), read(ROOT/COMPAT), sha(ROOT/COMPAT_RESULT), sha(ROOT/COMPAT))
    load('scripts/reproduce_lm_pylm_compat_v2.py').authenticate(read(ROOT/COMPAT))
    for name, receipt in plan['borrowed_runtime_trees'].items():
        if tree_receipt(name) != receipt: raise ValueError('Borrowed runtime membership/bytes changed: '+name)
    for name, checksum in plan['extra_runtime_files'].items():
        if sha(name) != checksum: raise ValueError('Construction runtime file changed: '+name)
    if sha(WORKBOOK) != WORKBOOK_SHA: raise ValueError('Accepted semantic workbook changed')


def write(path, body, cap=65536):
    encoded = (json.dumps(body, indent=2, allow_nan=False)+'\n').encode()
    if len(encoded) > cap: raise ValueError('Construction JSON cap')
    with Path(path).open('xb') as handle: handle.write(encoded)


def prepare(output):
    # Hashing and static JSON inspection only; no candidate package/native import.
    compat = read(ROOT/COMPAT)
    check_compatibility(read(ROOT/COMPAT_RESULT), read(ROOT/COMPAT_EXIT), compat, sha(ROOT/COMPAT_RESULT), sha(ROOT/COMPAT))
    dry = read(ROOT/DRY)
    if sha(ROOT/DRY) != DRY_SHA or not dry['passed'] or dry['native_model_constructed'] is not False:
        raise ValueError('Exact accepted dry graph required')
    if read(ROOT/'results/isosplicer_lm_pylm_compat_saved_independent_review_v2.json')['passed'] is not True:
        raise ValueError('Independent saved CME review required')
    borrowed = read(ROOT/'models/isosplicer_lm_payload_stage_protocol_v1.json')['borrowed']
    packages = {'numpy', 'pandas', 'python-dateutil', 'pytz', 'tzdata', 'packaging'}
    selected = [row for row in borrowed if row['name'] in packages]
    if {row['name'] for row in selected} != packages: raise ValueError('Complete declared pandas dependency set required')
    trees = {name: tree_receipt(name) for row in selected for name in row['allowed_paths']}
    stage = read(ROOT/'results/isosplicer_lm_payload_stage_v1.json')
    wheels = [row for row in stage['artifacts'] if row['id'] in {'wheel_openpyxl', 'wheel_et-xmlfile'}]
    if len(wheels) != 2: raise ValueError('Exactly two previously authenticated XLSX wheels required')
    extra = {row['private_archive_path']: row['download']['SHA256'] for row in wheels}
    extra[WORKBOOK] = WORKBOOK_SHA
    plan = {'schema': 'vhcell.isosplicer_native_construction.v1', 'status': 'DRAFT_ROOT_PEER_REVIEW_REQUIRED',
            'action': 'source_AST_genuine_CME_construction_and_save_only',
            'native_construction_and_save_authorized': False, 'SSA_authorized': False,
            'PYTHONHASHSEED': '0', 'source_sha256': SOURCE_SHA, 'dry_sha256': DRY_SHA,
            'selected_source_functions': sorted(FUNCTIONS), 'expected_dimensions': {'species': 75, 'reactions': 82},
            'limits': LIMITS, 'input_sha256': {name: sha(ROOT/name) for name in INPUTS},
            'borrowed_runtime_trees': trees, 'extra_runtime_files': extra,
            'XLSX_archives': [row['private_archive_path'] for row in wheels],
            'python': compat['python'], 'reader_python': compat['reader_python'],
            'compatibility_protocol_sha256': sha(ROOT/COMPAT), 'workbook': WORKBOOK,
            'packages': {'numpy': '2.4.6', 'pandas': '2.3.3', 'openpyxl': '3.1.5', 'et_xmlfile': '2.0.0'},
            'scope': 'One genuine unchanged CME construction and save, actual accepted XLSX read twice through unchanged AST functions, exact dry-graph/source-derived operator comparison. No solver, hook, SSA, kinetic fit or cell-context transfer.',
            'future_SSA_is_separate': {'source_horizon': 232, 'maxSteps_proposal': 5000000,
                'conditional_signed_count_envelope': 18050000, 'fresh_solver_and_genes_required': True,
                'first_hook_must_be_less_than': 1.9, 'one_shot_transcription_gate': True,
                'free_factor_reset_is_external_not_conserved': True},
            'supersedes_unexecuted_preparation': 'models/isosplicer_native_construction_draft_v3.json',
            'preparation_revision': 'Explicit actual package-origin guards supplement exact borrowed tree/archive bytes. All prior unexecuted drafts/code remain preserved. Signed-zero exact rate comparison and512KiB bounded private engine map evidence remain inside2MiB private cap.'}
    validate_plan(dict(plan, status='FROZEN_ROOT_REVIEWED', native_construction_and_save_authorized=True))
    authenticate(plan); write(output, plan, 65536)
    return {'draft': str(output), 'SHA256': sha(output), 'project_pins': len(plan['input_sha256']),
            'borrowed_trees': len(trees), 'candidate_imports_or_source_calls': 0}


def construct_source_model(CME, np, pd, workbook):
    """Future native worker entry; the unchanged source calls two real readers."""
    from vhcell.isosplicer_dry import select_functions
    reads = []
    def read_excel(name, *args, **kwargs):
        if str(name) != str(workbook) or args or kwargs or sha(name) != WORKBOOK_SHA:
            raise ValueError('Only two exact default reads of the accepted workbook permitted')
        reads.append(str(name)); return pd.read_excel(name)
    namespace, provenance = select_functions((ROOT/SOURCE).read_bytes(), SOURCE_SHA, FUNCTIONS,
        {'np': np, 'pd': SimpleNamespace(DataFrame=pd.DataFrame, read_excel=read_excel), 'CME': CME})
    with warnings.catch_warnings(record=True) as observed, redirect_stdout(io.StringIO()) as printed:
        warnings.simplefilter('always')
        values = namespace['setSimVars'](varsFile=None); model = namespace['initSim'](values); genes = {}
        folder = str(Path(workbook).parent)+'/'
        namespace['getGeneData'](folder, 'SRSF6', genes, mID=1)
        namespace['getIsoforms'](model, genes, folder, 'SRSF6', mID=1)
        namespace['trscRxns'](model, genes, values, coTrsc=True)
        namespace['splicingRxnsUniform'](model, genes, values)
    if reads != [str(workbook)]*2: raise ValueError('Exactly two unchanged default source workbook reads required')
    evidence = {'source_provenance': provenance, 'read_excel_calls': reads,
        'warnings': [{'category': type(item.message).__name__, 'text': str(item.message)[:1000]} for item in observed],
        'stdout_bytes': len(printed.getvalue().encode()), 'stdout_SHA256': hashlib.sha256(printed.getvalue().encode()).hexdigest()}
    return model, genes, values, evidence


def worker(plan, private, mode):
    # No native import occurs in prepare/controller/test modes.
    resource.setrlimit(resource.RLIMIT_CPU, (15, 15)); resource.setrlimit(resource.RLIMIT_AS, (1024**3,)*2)
    if os.environ.get('PYTHONHASHSEED') != '0' or sys.flags.hash_randomization != 0:
        raise ValueError('Hash seed zero required before interpreter startup')
    import numpy as np
    from vhcell.isosplicer_native import expected_operator, check_python_model, check_saved_operator
    dry = read(ROOT/DRY)['records']; expected = expected_operator(dry)
    compat = read(ROOT/COMPAT); helper = load('scripts/reproduce_lm_pylm_compat_v2.py')
    if mode == 'engine':
        import lm, h5py, pandas as pd, openpyxl, et_xmlfile
        from pyLM import CME
        versions = {'numpy': np.__version__, 'pandas': pd.__version__, 'openpyxl': openpyxl.__version__, 'et_xmlfile': et_xmlfile.__version__}
        if versions != plan['packages'] or pd.options.mode.copy_on_write: raise ValueError('Exact source pandas/XLSX runtime required')
        check_module_origins({'numpy': np, 'pandas': pd, 'h5py': h5py, 'openpyxl': openpyxl, 'et_xmlfile': et_xmlfile}, plan, compat)
        if Path(lm.__file__).resolve() != Path(compat['binding_proxy']).resolve(): raise ValueError('Actual native proxy differs')
        for name in ['pyLM', 'pyLM.CME', 'pyLM.LMLogger', 'pyLM.ipyInterface']:
            actual = str(Path(sys.modules[name].__file__).resolve())
            if actual not in compat['source_SHA256'] or sha(actual) != compat['source_SHA256'][actual]: raise ValueError('Actual CME source differs')
        mapping = load('scripts/observe_lm_mappings_v2.py'); before = mapping.observe(CME.tqdm)
        helper.verify_hdf5_providers(before['ELF_files'], compat)
        model, genes, values, evidence = construct_source_model(CME, np, pd, plan['workbook'])
        check_python_model(model, dry)
        actual_params = {str(k): float(v) for k, v in values['Values'].items()}
        if actual_params != dry['parameters_actual'] or len(model.species_id) != 75 or len(model.reactions) != 82 or model.parameters:
            raise ValueError('Every source default/dimension/empty simulation parameter contract must match')
        graph = {'species': model.species_id, 'particle_map': model.particleMap, 'initial_counts': model.initial_counts,
                 'reactions': [[a, b, float(k)] for a, b, k in model.reactions], 'parameters_actual': actual_params,
                 'volume': model.volume, 'construction_evidence': evidence, 'native_solver_calls': 0}
        write(private/'python_graph.json', graph, 98304)
        filename = private/'SRSF6.lm'
        if filename.exists(): raise ValueError('Fresh native file required')
        model.save(str(filename))
        after = mapping.observe(CME.tqdm); helper.verify_hdf5_providers(after['ELF_files'], compat)
        write(private/'engine.json', {'passed': True, 'native_file_SHA256': sha(filename),
              'mapped_before': before, 'mapped_after': after, 'SSA_calls': 0}, LIMITS['private_engine_receipt_bytes'])
    else:
        if os.environ.get('LD_LIBRARY_PATH') or any(name in sys.modules for name in ['lm', '_pythonlm', 'pyLM']):
            raise ValueError('Separate reader must not load native LM')
        import h5py
        if h5py.__version__ != '3.16.0' or h5py.version.hdf5_version != '2.0.0' or np.__version__ != '2.4.6': raise ValueError('Exact validated reader required')
        if not Path(h5py.__file__).resolve().is_relative_to(Path(compat['reader_import_path'])): raise ValueError('Separate reader origin changed')
        with h5py.File(private/'SRSF6.lm', 'r') as file:
            group = file['Model/Reaction']
            arrays = {k: group[v][...] for k, v in {'initial': 'InitialSpeciesCounts', 'types': 'ReactionTypes',
                      'rates': 'ReactionRateConstants', 'S': 'StoichiometricMatrix', 'D': 'DependencyMatrix'}.items()}
            check_saved_operator(arrays, expected)
            for key, value in [('numberSpecies', 75), ('numberReactions', 82)]:
                attr = np.asarray(group.attrs[key])
                if attr.shape != (1,) or attr.dtype != np.dtype('<u4') or attr.item() != value: raise ValueError('Native dimension attribute mismatch')
            names = file['Parameters/SpeciesNames']; kind = h5py.check_string_dtype(names.dtype)
            if (names.shape != (75, 1) or kind is None or kind.encoding != 'utf-8'
                    or names.asstr()[...].reshape(-1).tolist() != dry['species_in_source_order']
                    or 'speciesNames' in file['Parameters'] or 'speciesNames' in file['Parameters'].attrs
                    or len(file['Parameters'].attrs) or list(file.get('Simulations', {}))):
                raise ValueError('Source names/empty parameters/no trajectory contract failed')
        np.savez_compressed(private/'native_operator.npz', **arrays)
        write(private/'reader.json', {'passed': True, 'species': 75, 'reactions': 82,
              'exact_initial_type_rate_S_D_comparison': True, 'all_nine_unused_rate_slots_nan': True,
              'UTF8_source_order_names_exact': True, 'simulation_groups': 0, 'SSA_calls': 0})


def run(protocol, expected_sha):
    started = time.monotonic()
    if sha(protocol) != expected_sha: raise ValueError('Protocol changed')
    plan = read(protocol); validate_plan(plan); authenticate(plan)
    helper = load('scripts/reproduce_lm_conformance.py'); watchdog = load('scripts/supervise_lm_payloads.py')
    result = ROOT/'results/isosplicer_native_construction_v1.json'
    if result.exists(): raise ValueError('Fresh native-construction result required')
    os.umask(0o077); os.sched_setaffinity(0, {min(os.sched_getaffinity(0))}); resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    private = None; commands = []; failure = None
    compat = read(ROOT/COMPAT)
    def guard():
        if sha(protocol) != expected_sha or time.monotonic()-started > 60: raise RuntimeError('Construction integrity/wall guard')
        memory = next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
        if memory < 6*1024**3 or min(shutil.disk_usage(ROOT).free, shutil.disk_usage('/run/user/1000').free) < 1024**3: raise RuntimeError('Construction memory/disk floor')
        total = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
        if total+read(ROOT/'results/resource_budget_phase_v4.json')['reserved_future_output_bytes']+131072 >= 1024**3: raise RuntimeError('Construction project guard')
        own = helper.private_bytes(private) if private else 0
        fixed = list(dict.fromkeys(compat['watched_private_prefixes']+[read(ROOT/COMPAT_RESULT)['private_prefix']]))
        if own > 2*1024**2 or own+sum(helper.private_bytes(p) for p in fixed) > 384*1024**2: raise RuntimeError('Construction private-byte guard')
        descendants = watchdog.owned_descendants(); rss = 0
        for row in descendants+[{'pid': os.getpid()}]:
            try: rss += int((Path('/proc')/str(row['pid'])/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except FileNotFoundError: pass
        usage = resource.getrusage(resource.RUSAGE_SELF); children = resource.getrusage(resource.RUSAGE_CHILDREN)
        if rss > 1024**3 or usage.ru_utime+usage.ru_stime+children.ru_utime+children.ru_stime+helper.process_cpu_seconds(row['pid'] for row in descendants) > 30:
            raise RuntimeError('Construction CPU/RSS guard')
    try:
        guard(); private = Path(tempfile.mkdtemp(prefix='vhcell-isosplicer-construction-', dir='/run/user/1000')); private.chmod(0o700)
        for name in ['modules', 'borrowed', 'tmp', 'cache', 'config']: (private/name).mkdir(mode=0o700)
        for path in [compat['binding_proxy'], compat['binding_extension']]: (private/'modules'/Path(path).name).symlink_to(path)
        for path in plan['borrowed_runtime_trees']: (private/'borrowed'/Path(path).name).symlink_to(path, target_is_directory=True)
        common = {'PATH': str(Path(plan['python']).parent)+':/usr/bin:/bin', 'HOME': os.environ['HOME'], 'LC_ALL': 'C',
                  'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1', 'PYTHONHASHSEED': '0',
                  'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'TMPDIR': str(private/'tmp'),
                  'XDG_CACHE_HOME': str(private/'cache'), 'XDG_CONFIG_HOME': str(private/'config')}
        native = dict(common, LD_LIBRARY_PATH=compat['native_LD_LIBRARY_PATH'],
            PYTHONPATH=os.pathsep.join([str(private/'modules'), str(ROOT/'src'), compat['reader_import_path'],
                str(private/'borrowed'), compat['tqdm_root'], compat['source_parent']]+plan['XLSX_archives']))
        reader = dict(common, PYTHONPATH=compat['reader_import_path']+os.pathsep+str(ROOT/'src'))
        for mode, python, env in [('engine', plan['python'], native), ('reader', plan['reader_python'], reader)]:
            authenticate(plan); guard()
            argv = ['/usr/bin/env', '-i']+[key+'='+value for key, value in sorted(env.items())]+[python]
            if mode == 'engine': argv += ['-S']
            argv += [str(Path(__file__).resolve()), '--mode', mode, '--protocol', str(protocol), '--protocol-sha', expected_sha, '--private', str(private)]
            observed = watchdog.supervised(argv, private/(mode+'.log'), wall_seconds=60-(time.monotonic()-started), grace_seconds=3, probe=guard, log_cap=32768)
            commands.append({'mode': mode, 'argv': argv, 'result': observed})
            if not observed['passed']: raise RuntimeError('Construction worker failed: '+mode)
        if read(private/'reader.json')['passed'] is not True: raise ValueError('Saved operator comparison failed')
        authenticate(plan); guard()
    except BaseException as error: failure = {'type': type(error).__name__, 'message': str(error)}
    finally:
        try:
            authenticate(plan)
            if sha(protocol) != expected_sha: raise ValueError('Protocol changed at exit')
        except Exception as error:
            if failure is None: failure = {'type': 'IntegrityError', 'message': str(error)}
            else: failure['exit_integrity_error'] = str(error)
        write(result, {'passed': failure is None, 'failure': failure, 'protocol_SHA256': expected_sha,
              'private_prefix': str(private) if private else None, 'commands': commands,
              'private_artifacts': helper.file_receipts(p for p in private.rglob('*') if p.is_file()) if private else {},
              'wall_seconds': time.monotonic()-started, 'SSA_calls': 0, 'source_or_parameters_modified': False,
              'scope': 'Source-default native construction/save equivalence only; no gene trajectory or biological prediction.'})
    if failure: raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--mode', choices=['prepare', 'run', 'engine', 'reader'], default='prepare')
    parser.add_argument('--output', type=Path); parser.add_argument('--protocol', type=Path); parser.add_argument('--protocol-sha'); parser.add_argument('--private', type=Path); args = parser.parse_args()
    if args.mode == 'prepare':
        if args.output is None: raise ValueError('Draft path required')
        print(json.dumps(prepare(args.output)))
    else:
        if args.protocol is None or not args.protocol_sha or sha(args.protocol) != args.protocol_sha: raise ValueError('Frozen protocol/hash required')
        if args.mode == 'run': run(args.protocol.resolve(), args.protocol_sha)
        else:
            plan = read(args.protocol); validate_plan(plan); authenticate(plan)
            if args.private is None or not args.private.is_dir(): raise ValueError('Existing controlled private prefix required')
            worker(plan, args.private, args.mode)
