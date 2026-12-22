#!/usr/bin/env python3
"""Draft a private LM build; execution requires a separately reviewed freeze.

This target-only build does not run install/setup.py, pyLM or an SSA model.
The existing payload supervisor handles each owned command tree unchanged.
"""
import argparse
import configparser
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import shutil
import stat
import subprocess
import sys
import tempfile
import time

ROOT = Path('/home/ubuntu/virtual-human-cell')
MIB = 1024**2
GIB = 1024**3
STAGE_PLAN = 'models/isosplicer_lm_payload_stage_protocol_v1.json'
STAGE_RESULT = 'results/isosplicer_lm_payload_stage_v1.json'
STAGE_EXIT = 'results/isosplicer_lm_payload_stage_v1_exit.json'


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(MIB), b''): checksum.update(chunk)
    return checksum.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def private_bytes(prefix):
    """Count owned regular bytes plus link text, never borrowed target trees."""
    total = 0
    for path in Path(prefix).rglob('*'):
        metadata = path.lstat()
        if stat.S_ISREG(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode):
            total += metadata.st_size
        elif not stat.S_ISDIR(metadata.st_mode):
            raise ValueError('Unexpected private special file: ' + str(path))
    return total


def readonly_alias(alias, target, runtime, allowed_roots):
    alias = Path(alias).absolute(); target = Path(target)
    original_runtime = Path(runtime).absolute()
    # Check both lexical placement and every existing parent before mkdir.
    if '..' in alias.parts or not alias.is_relative_to(original_runtime):
        raise ValueError('Alias leaves fresh runtime')
    runtime = original_runtime.resolve()
    alias = runtime / alias.relative_to(original_runtime)
    if not target.exists() or not any(target.resolve().is_relative_to(Path(p).resolve()) for p in allowed_roots):
        raise ValueError('Target is outside the explicit read-only allowlist')
    parent = alias.parent
    while parent != runtime:
        if parent.is_symlink(): raise ValueError('Alias parent is a link')
        parent = parent.parent
    if alias.exists() or alias.is_symlink(): raise FileExistsError(alias)
    alias.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    alias.symlink_to(target.resolve(), target_is_directory=target.is_dir())


def check_cache(text, required):
    values = {}
    for line in text.splitlines():
        if not line or line.startswith(('#', '//')): continue
        match = re.fullmatch(r'([^:=]+):[^=]+=(.*)', line)
        if match:
            key, value = match.groups()
            if key in values: raise ValueError('Duplicate cache key: ' + key)
            values[key] = value
    for key, expected in required.items():
        if values.get(key) != expected:
            raise ValueError('CMake cache mismatch: ' + key)
    return {key: values[key] for key in required}


def check_binding(proxy, symbols):
    imported = set(re.findall(r'\bimport\s+(_[A-Za-z0-9_]+)', proxy))
    initializers = set(re.findall(r'\b(PyInit_[A-Za-z0-9_]+|init[A-Za-z0-9_]+)\s*$', symbols, re.M))
    if imported != {'_pythonlm'} or initializers != {'PyInit__pythonlm'}:
        raise ValueError('Proxy, Python3 initializer and selected target disagree')


def check_target_help(text):
    if not re.search(r'^\.\.\. _pythonlm(?:\s|$)', text, re.M):
        raise ValueError('Exact dynamic target absent from generated help')


def build_commands(cmake, build):
    return [[cmake, '--build', str(build), '--target', 'help'],
            [cmake, '--build', str(build), '--target', '_pythonlm', '--parallel', '1', '--verbose']]


def require_frozen(plan, actual, expected):
    if (actual != expected or plan.get('status') != 'FROZEN_ROOT_REVIEWED'
            or plan.get('action') != 'configure_build_dynamic_and_direct_binding_import_only'):
        raise ValueError('Separately frozen root-reviewed build protocol required')


def hdf5_config(include, aliases):
    # An explicit package config uses FindHDF5's supported imported-target
    # route. It neither edits HDF5 nor pretends /usr wrapper scripts relocate.
    names = {'hdf5':'libhdf5_serial.so.103', 'hdf5_cpp':'libhdf5_serial_cpp.so.103',
             'hdf5_hl':'libhdf5_serial_hl.so.100', 'hdf5_hl_cpp':'libhdf5_serial_hl_cpp.so.100'}
    paths = [str(include)] + [aliases.get(name, '') for name in names.values()]
    if any(not p.startswith('/') or any(c in p for c in [';', '"', '\n', '$', '\\']) for p in paths):
        raise ValueError('Literal absolute HDF5 paths required')
    lines = ['set(HDF5_FOUND TRUE)', 'set(HDF5_VERSION "1.10.10")',
             'set(HDF5_ENABLE_PARALLEL FALSE)', f'set(HDF5_INCLUDE_DIR "{include}")']
    dependencies = {'hdf5_cpp':'hdf5::hdf5', 'hdf5_hl':'hdf5::hdf5',
                    'hdf5_hl_cpp':'hdf5::hdf5_cpp;hdf5::hdf5_hl'}
    for name, soname in names.items():
        lines.extend([f'add_library(hdf5::{name} SHARED IMPORTED)',
            f'set_target_properties(hdf5::{name} PROPERTIES IMPORTED_CONFIGURATIONS RELEASE',
            f'  IMPORTED_LOCATION_RELEASE "{aliases[soname]}"',
            f'  INTERFACE_INCLUDE_DIRECTORIES "{include}"',
            f'  INTERFACE_LINK_LIBRARIES "{dependencies.get(name, "")}")'])
    return '\n'.join(lines) + '\n'


def build_environment(runtime, wheel_roots, native, base_prefix, original_home):
    if not original_home: raise ValueError('Original HOME must be preserved')
    return {'PATH':str(runtime/'bin')+':/usr/bin:/bin', 'LC_ALL':'C',
        'HOME':original_home, 'TMPDIR':str(runtime/'tmp'),
        'XDG_CACHE_HOME':str(runtime/'cache'), 'XDG_CONFIG_HOME':str(runtime/'config'),
        'MPLCONFIGDIR':str(runtime/'matplotlib'),
        'PYTHONDONTWRITEBYTECODE':'1', 'PYTHONNOUSERSITE':'1',
        'PYTHONPATH':os.pathsep.join(wheel_roots+[str(runtime/'borrowed')]),
        'LD_LIBRARY_PATH':str(runtime/'lib')+':'+str(base_prefix/'lib'),
        'SWIG_LIB':str(native/'usr/share/swig4.0'), 'PIP_NO_INDEX':'1',
        'PIP_DISABLE_PIP_VERSION_CHECK':'1', 'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1',
        'MKL_NUM_THREADS':'1', 'CMAKE_BUILD_PARALLEL_LEVEL':'1'}


def cython_console_script(metadata, python):
    """Render the genuine console entry, without importing package code."""
    entries = configparser.ConfigParser(interpolation=None, strict=True)
    try:
        entries.read_string(metadata)
        target = entries.get('console_scripts', 'cython')
    except configparser.Error as error:
        raise ValueError('Unambiguous Cython console metadata required') from error
    if target != 'Cython.Compiler.Main:setuptools_main':
        raise ValueError('Unexpected Cython console entrypoint')
    if not re.fullmatch(r'/[A-Za-z0-9_./-]+', python) or len(python.encode()) > 200:
        raise ValueError('Safe absolute private interpreter path required')
    return ('#!'+python+'\n'
            '# Console entry derived from authenticated Cython wheel metadata.\n'
            'import sys\n'
            'from Cython.Compiler.Main import setuptools_main\n'
            'if __name__ == "__main__":\n'
            '    sys.exit(setuptools_main())\n')


def write_cython_cli(metadata, expected, python, executable):
    metadata = Path(metadata); executable = Path(executable)
    if digest(metadata) != expected: raise ValueError('Cython console metadata changed')
    script = cython_console_script(metadata.read_text(), python)
    with executable.open('x') as handle: handle.write(script)
    executable.chmod(0o700)
    return {'path':str(executable),'SHA256':digest(executable),
            'entrypoint_metadata_path':str(metadata),'entrypoint_metadata_SHA256':expected,
            'target':'Cython.Compiler.Main:setuptools_main'}


def load_script(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def authenticate(plan):
    for relative, expected in plan['input_SHA256'].items():
        if digest(ROOT / relative) != expected: raise ValueError('Input changed: ' + relative)
    stage = load_script('lm_payload_source', 'scripts/stage_lm_payloads.py')
    stage.authenticate(read(ROOT / STAGE_PLAN))
    for item in plan['private_input_files']:
        path = Path(item['path'])
        if path.stat().st_size != item['bytes'] or digest(path) != item['SHA256']:
            raise ValueError('Private input changed: ' + str(path))
    # The pinned inventories authenticate extracted files without duplicating
    # thousands of coefficients/paths in the durable draft.
    result = read(ROOT / STAGE_RESULT)
    for artifact in result['artifacts']:
        base = Path(plan['payload_prefix']) / ('native' if artifact['id'].startswith('native_') else 'wheels/' + artifact['id'])
        for row in read(artifact['source_private_inventory']):
            path = base / row['path']
            if row['kind'] == 'regular' and (path.stat().st_size != row['bytes'] or digest(path) != row['SHA256']):
                raise ValueError('Extracted file changed: ' + str(path))
            if row.get('link_deferred') and (path.exists() or path.is_symlink()):
                raise ValueError('Preserved payload link was materialized')
    for item in plan['host_tools'].values():
        if str(Path(item['path']).resolve()) != item['resolved_path'] or digest(item['path']) != item['SHA256']:
            raise ValueError('Host tool changed: ' + item['path'])
    for path, expected in plan['host_build_input_SHA256'].items():
        if digest(path) != expected: raise ValueError('Host build input changed: ' + path)
    cython_entry = plan['cython_console_entrypoint']
    metadata = Path(cython_entry['metadata_path'])
    if digest(metadata) != cython_entry['metadata_SHA256']:
        raise ValueError('Registered Cython console metadata changed')
    cython_console_script(metadata.read_text(), '/private/python/bin/python')


def prepare(output):
    """Metadata only: inspect saved files/ELFs, never invoke package tools."""
    stage = read(ROOT / STAGE_RESULT); outer = read(ROOT / STAGE_EXIT); source = read(ROOT / STAGE_PLAN)
    if not stage['passed'] or not outer['passed']: raise ValueError('Accepted payload stage required')
    source_module = load_script('lm_stage_preparer', 'scripts/stage_lm_payloads.py')
    source_module.authenticate(source)
    prefix = Path(stage['private_prefix']); native = prefix / 'native'
    files = {}; aliases = {}; notices = []
    for artifact in stage['artifacts']:
        archive = Path(artifact['private_archive_path']); inventory = Path(artifact['source_private_inventory'])
        if digest(archive) != artifact['download']['SHA256'] or digest(inventory) != artifact['inventory']['SHA256']:
            raise ValueError('Saved archive/inventory differs')
        for path in [archive, inventory]:
            files[str(path)] = {'path': str(path), 'bytes': path.stat().st_size, 'SHA256': digest(path)}
        base = native if artifact['id'].startswith('native_') else prefix / 'wheels' / artifact['id']
        for row in read(inventory):
            if row['kind'] != 'regular': continue
            path = base / row['path']
            if path.stat().st_size != row['bytes'] or digest(path) != row['SHA256']:
                raise ValueError('Extracted input differs: ' + str(path))
            if row.get('notice'): notices.append(str(path))
            with path.open('rb') as handle: magic = handle.read(4)
            if artifact['id'].startswith('native_') and '.so' in path.name and magic == b'\x7fELF':
                text = subprocess.run(['/usr/bin/readelf', '-d', str(path)], check=True, capture_output=True, text=True, timeout=10).stdout
                names = re.findall(r'\(SONAME\).*\[([^\]]+)\]', text)
                if len(names) != 1 or '/' in names[0]: raise ValueError('Expected one safe SONAME')
                if names[0] in aliases: raise ValueError('Conflicting SONAME')
                aliases[names[0]] = str(path)
    tools = {}
    for name, path in {'cmake':'/usr/bin/cmake', 'make':'/usr/bin/make', 'cc':'/usr/bin/cc',
                       'cxx':'/usr/bin/c++', 'readelf':'/usr/bin/readelf', 'nm':'/usr/bin/nm',
                       'env':'/usr/bin/env', 'python':sys.executable}.items():
        tools[name] = {'path':path, 'resolved_path':str(Path(path).resolve()), 'SHA256':digest(path)}
    hdf5_header = native/'usr/include/hdf5/serial/H5pubconf.h'
    if not re.search(r'^#define H5_VERSION "1\.10\.10"$', hdf5_header.read_text(), re.M):
        raise ValueError('Actual HDF5 header version differs')
    if not (native/'usr/include/hdf5/serial/H5Cpp.h').is_file() or not (native/'usr/include/hdf5/serial/hdf5_hl.h').is_file():
        raise ValueError('Required C++/HL header component absent')
    inputs = dict(source['input_SHA256'])
    for relative in [STAGE_PLAN, STAGE_RESULT, STAGE_EXIT, 'runs/lm_payload_stage_v1.log',
                     'results/isosplicer_lm_payload_saved_independent_review_v1.json',
                     'scripts/build_lm_cpu.py', 'tests/test_lm_cpu_build.py',
                     'scripts/run_lm_cpu_build.sh']:
        inputs[relative] = digest(ROOT / relative)
    cython_metadata = prefix/'wheels/wheel_cython/Cython-0.29.37.dist-info/entry_points.txt'
    cython_metadata_sha = '554f0d5fc82743215bcaa8963337e1f411ef60cba84114b735b9b790a70a41e6'
    if digest(cython_metadata) != cython_metadata_sha: raise ValueError('Expected acquired Cython metadata differs')
    cython_console_script(cython_metadata.read_text(), '/private/python/bin/python')
    previous = 'models/isosplicer_lm_cpu_build_draft_v2.json'
    plan = {'schema':'vhcell.lm_cpu_build_plan.v1', 'status':'DRAFT_ROOT_PEER_REVIEW_REQUIRED',
            'revision':3, 'supersedes_unexecuted_draft':previous,
            'superseded_draft_SHA256':digest(ROOT/previous),
            'revision_reason':'Provide genuine authenticated-wheel Cython console entrypoint before configure, with actual version invocation and explicit CYTHON_EXECUTABLE cache guard. Native source/physics/packages/resources/target scope unchanged.',
            'action':'configure_build_dynamic_and_direct_binding_import_only',
            'candidate_commit':source['candidate_commit'], 'input_SHA256':inputs,
            'private_input_files':list(files.values()), 'host_tools':tools,
            'host_build_input_SHA256':{str(path):digest(path) for path in [
                *[Path('/usr/share/cmake-3.28/Modules')/(name+'.cmake') for name in
                  ['FindHDF5','FindProtobuf','FindSWIG','UseSWIG','FindPythonInterp','FindPythonLibs','FindThreads','GNUInstallDirs']],
                Path(sys.base_prefix)/'include/python3.11/Python.h', Path(sys.base_prefix)/'lib/libpython3.11.so']},
            'source_prefix':source['source_private_prefix'], 'payload_prefix':str(prefix),
            'fixed_private_prefixes':[source['source_private_prefix'], source['Python_metadata_private_prefix'], str(prefix)],
            'native_prefix':str(native), 'SONAME_aliases':aliases, 'borrowed':source['borrowed'],
            'wheel_roots':[str(prefix/'wheels'/a['id']) for a in source['artifacts'] if a['kind']=='wheel'],
            'preserved_notice_paths':notices,
            'HDF5_header_version':{'path':str(hdf5_header),'SHA256':digest(hdf5_header),'version':'1.10.10'},
            'cython_console_entrypoint':{'metadata_path':str(cython_metadata),
                'metadata_SHA256':cython_metadata_sha,'target':'Cython.Compiler.Main:setuptools_main',
                'version':'0.29.37'},
            'new_private_file_cap_bytes':160*MIB, 'combined_private_file_cap_bytes':384*MIB,
            'minimum_MemAvailable_bytes':6*GIB, 'minimum_root_tmpfs_free_bytes':GIB,
            'project_cap_bytes':GIB, 'other_durable_reserve_bytes':3*MIB,
            'aggregate_process_RSS_cap_bytes':2*GIB, 'process_address_space_bytes':2*GIB,
            'command_log_cap_bytes':2*MIB, 'work_wall_seconds':880, 'outer_wall_seconds':900,
            'maximum_current_durable_output_bytes':128*1024,
            'durable_receipt':'results/isosplicer_lm_cpu_build_v1.json',
            'durable_exit':'results/isosplicer_lm_cpu_build_v1_exit.json',
            'network_payload_acquisition_allowed':False, 'install_default_all_static_jLM_pyLM_SSA_allowed':False,
            'shared_environment_writes_allowed':False, 'automatic_source_compatibility_patches_allowed':False,
            'HDF5_scope':'Direct lm binding probe excludes h5py. Unchanged pyLM.CME eagerly imports h5py; mixed-HDF5 compatibility remains a separate gate.'}
    authenticate(plan)
    body=json.dumps(plan,indent=2)+'\n'
    if len(body.encode())>64*1024: raise ValueError('Draft metadata size cap')
    with Path(output).open('x') as handle: handle.write(body)
    print(json.dumps({'draft':str(output),'SHA256':digest(output),'private_inputs':len(files),'SONAME_aliases':len(aliases)}))


def execute(protocol, expected):
    plan = read(protocol); require_frozen(plan, digest(protocol), expected); authenticate(plan)
    output = ROOT / plan['durable_receipt']; exit_path = ROOT / plan['durable_exit']
    if output.exists() or exit_path.exists(): raise ValueError('Fresh build output paths required')
    watchdog = load_script('lm_owned_supervisor', 'scripts/supervise_lm_payloads.py')
    started = time.monotonic(); runtime = None; records = []; failure = None; evidence = {}
    os.umask(0o077)
    original_affinity = os.sched_getaffinity(0); os.sched_setaffinity(0, {min(original_affinity)})
    resource.setrlimit(resource.RLIMIT_AS, (plan['process_address_space_bytes'], plan['process_address_space_bytes']))

    def probe():
        if digest(protocol) != expected: raise ValueError('Frozen build protocol changed')
        if time.monotonic()-started > plan['work_wall_seconds']: raise TimeoutError('Whole build work deadline')
        available = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
        if available < plan['minimum_MemAvailable_bytes']: raise RuntimeError('MemAvailable floor')
        if min(shutil.disk_usage(ROOT).free, shutil.disk_usage('/run/user/1000').free) < GIB:
            raise RuntimeError('Root/tmpfs free floor')
        project = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
        if project + plan['other_durable_reserve_bytes'] + plan['maximum_current_durable_output_bytes'] >= GIB:
            raise RuntimeError('Project reserve floor')
        new_bytes = private_bytes(runtime) if runtime else 0
        fixed = sum(private_bytes(p) for p in plan['fixed_private_prefixes'])
        if new_bytes > plan['new_private_file_cap_bytes'] or fixed+new_bytes > plan['combined_private_file_cap_bytes']:
            raise RuntimeError('Private build/combined byte cap')
        rss = 0
        for item in watchdog.owned_descendants() + [{'pid':os.getpid()}]:
            try:
                rss += next(int(line.split()[1])*1024 for line in (Path('/proc')/str(item['pid'])/'status').read_text().splitlines() if line.startswith('VmRSS:'))
            except (FileNotFoundError, StopIteration): pass
        if rss > plan['aggregate_process_RSS_cap_bytes']: raise RuntimeError('Aggregate owned RSS cap')

    def command(label, arguments, environment):
        # No shell interpolation; env is a pinned host executable, and the
        # reused supervisor supplies only its minimal host environment.
        authenticate(plan); probe()
        argv = [plan['host_tools']['env']['path'], '-i'] + [key+'='+value for key,value in sorted(environment.items())] + arguments
        log = runtime/'logs'/(label+'.log')
        result = watchdog.supervised(argv, log,
            wall_seconds=min(plan['work_wall_seconds']-(time.monotonic()-started), plan['work_wall_seconds']),
            probe=probe, log_cap=plan['command_log_cap_bytes'])
        records.append({'label':label, 'argv':argv, 'log':str(log), 'result':result})
        print(json.dumps({'phase':label,'passed':result['passed'],'private_prefix':str(runtime)}), flush=True)
        authenticate(plan); probe()
        if not result['passed']: raise RuntimeError('Owned command failed: '+label)
        return log.read_text(errors='replace')

    try:
        probe()
        runtime = Path(tempfile.mkdtemp(prefix='vhcell-lm-build-', dir='/run/user/1000')); runtime.chmod(0o700)
        for name in ['bin','lib','borrowed','tmp','logs','hdf5','python_modules','cache','config','matplotlib']:
            (runtime/name).mkdir(mode=0o700)
        os.chdir(runtime)  # Any unexpected relative output remains private.
        native = Path(plan['native_prefix'])
        for name in ['protoc', 'swig']:
            source = native/'usr/bin'/('swig4.0' if name=='swig' else name)
            shutil.copyfile(source, runtime/'bin'/name); (runtime/'bin'/name).chmod(0o700)
        for name, target in plan['SONAME_aliases'].items():
            readonly_alias(runtime/'lib'/name, target, runtime, [native])
        # Package roots are explicit PYTHONPATH entries outside venv site-
        # packages. Their .pth files cannot execute as automatic site hooks.
        for package in plan['borrowed']:
            for target in package['allowed_paths']:
                readonly_alias(runtime/'borrowed'/Path(target).name, target, runtime, [package['site_root']])
        include = native/'usr/include/hdf5/serial'
        (runtime/'hdf5/HDF5Config.cmake').write_text(hdf5_config(include, plan['SONAME_aliases']))
        environment = build_environment(runtime, plan['wheel_roots'], native, Path(sys.base_prefix), os.environ.get('HOME'))
        python_prefix = runtime/'python'
        command('private_python_prefix', [plan['host_tools']['python']['path'], '-m', 'venv', '--without-pip', '--symlinks', str(python_prefix)], environment)
        environment['PATH'] = str(python_prefix/'bin')+':'+environment['PATH']
        python = str(python_prefix/'bin/python')
        tool_versions = command('native_tool_identity', [python, '-c',
            'import os,subprocess; print(subprocess.check_output([os.environ["SWIG_TOOL"],"-version"],text=True)); print(subprocess.check_output([os.environ["SWIG_TOOL"],"-swiglib"],text=True)); print(subprocess.check_output([os.environ["PROTOC_TOOL"],"--version"],text=True))'],
            dict(environment, SWIG_TOOL=str(runtime/'bin/swig'), PROTOC_TOOL=str(runtime/'bin/protoc')))
        if '4.2.0' not in tool_versions or 'libprotoc 3.21.12' not in tool_versions or str(native/'usr/share/swig4.0') not in tool_versions:
            raise ValueError('Actual private tools/version/library directory mismatch')
        cython_entry = plan['cython_console_entrypoint']
        cython = runtime/'bin/cython'
        evidence['cython_console_entrypoint'] = write_cython_cli(cython_entry['metadata_path'],
            cython_entry['metadata_SHA256'], python, cython)
        cython_version = command('cython_console_identity', [str(cython), '--version'], environment)
        if not re.search(r'^Cython version 0\.29\.37$', cython_version.strip(), re.M):
            raise ValueError('Actual Cython console version differs')
        aliases = plan['SONAME_aliases']; build = runtime/'build'
        numpy_root = next(Path(path) for item in plan['borrowed'] if item['name']=='numpy'
                          for path in item['allowed_paths'] if Path(path).name=='numpy')
        required = {'CMAKE_INSTALL_PREFIX':str(python_prefix), 'CMAKE_PREFIX_PATH':str(python_prefix),
            'CMAKE_C_COMPILER':plan['host_tools']['cc']['path'], 'CMAKE_CXX_COMPILER':plan['host_tools']['cxx']['path'],
            'CMAKE_MAKE_PROGRAM':plan['host_tools']['make']['path'],
            'OPT_CUDA':'OFF','OPT_MPI':'OFF','OPT_VMD':'OFF','OPT_PYTHON':'ON',
            'CMAKE_BUILD_TYPE':'Release', 'HDF5_DIR':str(runtime/'hdf5'),
            'PYTHON_EXECUTABLE':python, 'PYTHON_INCLUDE_DIR':str(Path(sys.base_prefix)/'include/python3.11'),
            'PYTHON_LIBRARY':str(Path(sys.base_prefix)/'lib/libpython3.11.so'),
            'NUMPY_INCLUDE_DIR':str(numpy_root/'_core/include'),
            'Protobuf_INCLUDE_DIR':str(native/'usr/include'),
            'Protobuf_LIBRARY_RELEASE':aliases['libprotobuf.so.32'],
            'Protobuf_PROTOC_LIBRARY_RELEASE':aliases['libprotoc.so.32'],
            'Protobuf_PROTOC_EXECUTABLE':str(runtime/'bin/protoc'),
            'SWIG_EXECUTABLE':str(runtime/'bin/swig'), 'SWIG_DIR':str(native/'usr/share/swig4.0'),
            'CYTHON_EXECUTABLE':str(cython),
            'CMAKE_POLICY_DEFAULT_CMP0078':'OLD','CMAKE_POLICY_DEFAULT_CMP0086':'OLD',
            'UseSWIG_TARGET_NAME_PREFERENCE':'LEGACY','UseSWIG_MODULE_VERSION':'1'}
        configure = [plan['host_tools']['cmake']['path'], '-S', str(Path(plan['source_prefix'])/'src'), '-B',str(build), '-G','Unix Makefiles',
            '-DCMAKE_DISABLE_FIND_PACKAGE_Git=TRUE', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON']
        configure += ['-D'+key+':STRING='+value for key,value in required.items()]
        command('configure', configure, environment)
        evidence['required_cache'] = check_cache((build/'CMakeCache.txt').read_text(), required)
        help_command, target_command = build_commands(plan['host_tools']['cmake']['path'], build)
        check_target_help(command('target_help', help_command, environment))
        command('dynamic_target_build', target_command, environment)
        extension = build/'_pythonlm.so'; proxy = build/'lm.py'
        if not extension.is_file() or not proxy.is_file(): raise ValueError('Expected target/proxy files absent')
        symbols = command('initializer_symbols', [plan['host_tools']['nm']['path'],'-D','--defined-only',str(extension)], environment)
        check_binding(proxy.read_text(), symbols)
        dynamic = command('extension_dynamic_metadata',[plan['host_tools']['readelf']['path'],'-d',str(extension)],environment)
        if re.search(r'(libcuda|libcudart|libmpi)', dynamic, re.I): raise ValueError('Unexpected CUDA/MPI link')
        for original in [extension, proxy]:
            readonly_alias(runtime/'python_modules'/original.name, original, runtime, [build])
        import_environment = dict(environment, PYTHONPATH=str(runtime/'python_modules')+os.pathsep+environment['PYTHONPATH'])
        probe_text = command('direct_binding_import', [python,'-c',
            'import json,sys,pathlib,lm,numpy,_pythonlm; assert "h5py" not in sys.modules and "pyLM" not in sys.modules; '
            'assert sys.prefix=='+repr(str(python_prefix))+'; assert numpy.__version__=="2.4.6"; '
            'assert pathlib.Path(lm.__file__).resolve()==pathlib.Path('+repr(str(proxy))+').resolve(); '
            'assert pathlib.Path(_pythonlm.__file__).resolve()==pathlib.Path('+repr(str(extension))+').resolve(); '
            'assert hasattr(lm,"GillespieDSolver") and hasattr(lm,"SimulationFile"); '
            'print(json.dumps({"lm_file":lm.__file__,"numpy_version":numpy.__version__,"prefix":sys.prefix,"h5py_imported":False,"pyLM_imported":False}))'], import_environment)
        evidence.update({'direct_import_output':probe_text, 'binding_files':[
            {'path':str(p),'bytes':p.stat().st_size,'SHA256':digest(p)} for p in [extension,proxy]],
            'HDF5Config_SHA256':digest(runtime/'hdf5/HDF5Config.cmake'),
            'environment':import_environment, 'extension_dynamic_metadata':dynamic,
            'link_command_SHA256':digest(build/'CMakeFiles/_pythonlm.dir/link.txt')})
    except Exception as error:
        failure = {'type':type(error).__name__, 'message':str(error)}
    finally:
        try:
            authenticate(plan)
            if digest(protocol) != expected: raise ValueError('Frozen protocol changed at exit')
        except Exception as error:
            if failure is None: failure={'type':'IntegrityError','message':str(error)}
            else: failure['exit_integrity_error']=str(error)
        result = {'schema':'vhcell.lm_cpu_build_result.v1','passed':failure is None,'failure':failure,
            'protocol_SHA256':expected,'private_prefix':str(runtime) if runtime else None,
            'wall_seconds':time.monotonic()-started,'command_records':records,'evidence':evidence,
            'native_source_or_main_venv_writes_attempted':False,'default_all_install_pyLM_or_SSA_executed':False,
            'exit_input_authentication_passed':not (failure and (failure['type']=='IntegrityError' or 'exit_integrity_error' in failure)),
            'HDF5_mixed_import_compatibility_tested':False,
            'native_historical_backend_equality_proven':False}
        body=json.dumps(result,indent=2)+'\n'
        if len(body.encode())>80*1024: raise RuntimeError('Build result size cap')
        with output.open('x') as handle: handle.write(body)
        print(json.dumps({'passed':failure is None,'receipt':str(output),'SHA256':digest(output)}),flush=True)
    if failure: raise SystemExit(1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','run']);parser.add_argument('--output',type=Path)
    parser.add_argument('--protocol',type=Path);parser.add_argument('--protocol-sha')
    args=parser.parse_args()
    if Path.cwd().resolve()!=ROOT: raise ValueError('Remote project root required')
    if args.command=='prepare':
        if args.output is None: raise ValueError('Draft output required')
        prepare(args.output)
    else:
        if args.protocol is None or not args.protocol_sha: raise ValueError('Frozen protocol/hash required')
        execute(args.protocol,args.protocol_sha)


if __name__=='__main__': main()
