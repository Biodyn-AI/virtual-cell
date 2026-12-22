#!/usr/bin/env python3
"""Inspect an existing LM build and separately gate one direct import.

The failed build receipt and original build prefix are immutable inputs.
This stage never configures, rebuilds, installs, imports pyLM, or runs SSA.
"""
import argparse
import ast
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

ROOT=Path('/home/ubuntu/virtual-human-cell')
MIB=1024**2
GIB=1024**3
BUILD_PLAN='models/isosplicer_lm_cpu_build_protocol_v1.json'
BUILD_RESULT='results/isosplicer_lm_cpu_build_v1.json'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(MIB),b''):h.update(chunk)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def exact_builtin_fallback(node):
    if not isinstance(node,ast.Try) or len(node.body)!=1 or len(node.handlers)!=1 or node.orelse or node.finalbody:return False
    handler=node.handlers[0]
    if not isinstance(handler.type,ast.Name) or handler.type.id!='ImportError' or handler.name is not None or len(handler.body)!=1:return False
    first,second=node.body[0],handler.body[0]
    return (isinstance(first,ast.Import) and len(first.names)==1
        and first.names[0].name=='builtins' and first.names[0].asname=='__builtin__'
        and isinstance(second,ast.Import) and len(second.names)==1
        and second.names[0].name=='__builtin__' and second.names[0].asname is None)


def verify_binding(proxy,symbols):
    try:tree=ast.parse(proxy)
    except SyntaxError as error:raise ValueError('Proxy is not valid Python') from error
    fallbacks=[node for node in ast.walk(tree) if exact_builtin_fallback(node)]
    if len(fallbacks)!=1:raise ValueError('Exactly one source-shaped builtins compatibility fallback required')
    allowed_builtin_nodes={id(fallbacks[0].body[0]),id(fallbacks[0].handlers[0].body[0])}
    bindings=0
    for node in ast.walk(tree):
        if not isinstance(node,(ast.Import,ast.ImportFrom)):continue
        if isinstance(node,ast.ImportFrom) and node.module and any(part.startswith('_') for part in node.module.split('.')):
            raise ValueError('Unexpected private source module')
        for alias in node.names:
            if alias.name=='__builtin__' or alias.asname=='__builtin__':
                if id(node) not in allowed_builtin_nodes:raise ValueError('Builtin compatibility import outside exact fallback')
                continue
            if not any(part.startswith('_') for part in alias.name.split('.')):continue
            if (alias.name!='_pythonlm' or alias.asname is not None
                    or isinstance(node,ast.ImportFrom) and (node.module is not None or node.level!=1)):
                raise ValueError('Unexpected private binding import')
            bindings+=1
    if bindings!=2:raise ValueError('Expected direct and relative low-level binding imports')
    initializers=[]
    for line in symbols.splitlines():
        fields=line.split()
        if not fields:continue
        name=fields[-1]
        if name.startswith('PyInit_') or name.startswith('init_'):
            if len(fields)!=3 or fields[1]!='T' or not re.fullmatch(r'[0-9a-fA-F]+',fields[0]):
                raise ValueError('Initializer is not an exported defined text symbol')
            initializers.append(name)
    if initializers!=['PyInit__pythonlm']:raise ValueError('Wrong or ambiguous Python initializer')
    return {'binding_module':'_pythonlm','binding_imports':bindings,
            'initializer':'PyInit__pythonlm','compatibility_fallbacks':1,
            'scope':'Static saved proxy/nm conformance, not general Python sandboxing or import success.'}


def tree_fingerprint(prefix):
    rows=[];size=0
    for path in sorted(Path(prefix).rglob('*')):
        metadata=path.lstat();row={'path':str(path.relative_to(prefix)),'mode':stat.S_IMODE(metadata.st_mode)}
        if stat.S_ISREG(metadata.st_mode):row.update(kind='regular',bytes=metadata.st_size,SHA256=digest(path));size+=metadata.st_size
        elif stat.S_ISLNK(metadata.st_mode):row.update(kind='link',target=os.readlink(path));size+=metadata.st_size
        elif stat.S_ISDIR(metadata.st_mode):row.update(kind='directory')
        else:raise ValueError('Unexpected old-build special file')
        rows.append(row)
    body=json.dumps(rows,sort_keys=True,separators=(',',':')).encode()
    return {'SHA256':hashlib.sha256(body).hexdigest(),'entries':len(rows),'regular_and_link_bytes':size}


def saved_environment(argv):
    if argv[:2]!=['/usr/bin/env','-i']:raise ValueError('Expected explicit clean saved environment')
    environment={}
    for value in argv[2:]:
        if not re.match(r'^[A-Z][A-Z0-9_]*=',value):break
        key,content=value.split('=',1)
        if key in environment:raise ValueError('Duplicate saved environment key')
        environment[key]=content
    if not environment or 'HOME' not in environment or 'PATH' not in environment:raise ValueError('Saved environment incomplete')
    return environment


def require_frozen(plan,actual,expected):
    if actual!=expected or plan.get('status')!='FROZEN_ROOT_REVIEWED' or plan.get('action')!='validate_existing_binding_and_one_direct_import':
        raise ValueError('Separate reviewed frozen postbuild protocol required')


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def authenticate(plan):
    for relative,expected in plan['input_SHA256'].items():
        if digest(ROOT/relative)!=expected:raise ValueError('Project input changed: '+relative)
    old=load('unchanged_lm_build',ROOT/'scripts/build_lm_cpu.py');old.authenticate(read(ROOT/BUILD_PLAN))
    if tree_fingerprint(Path(plan['original_build_prefix']))!=plan['original_build_tree']:
        raise ValueError('Original build prefix changed')
    for item in plan['generated_files']:
        if Path(item['path']).stat().st_size!=item['bytes'] or digest(item['path'])!=item['SHA256']:raise ValueError('Saved generated file changed')
    verify_binding(Path(plan['proxy']).read_text(),Path(plan['saved_nm_log']).read_text())


def prepare(output):
    build_plan=read(ROOT/BUILD_PLAN);result=read(ROOT/BUILD_RESULT)
    if result['passed'] or result['failure']!={'type':'ValueError','message':'Proxy, Python3 initializer and selected target disagree'}:
        raise ValueError('Exact preserved guard-failure receipt required')
    labels={row['label']:row for row in result['command_records']}
    for name in ['private_python_prefix','native_tool_identity','cython_console_identity','configure','target_help','dynamic_target_build','initializer_symbols']:
        if not labels[name]['result']['passed']:raise ValueError('Prior build phase did not pass: '+name)
    original=Path(result['private_prefix']);proxy=original/'build/lm.py';extension=original/'build/_pythonlm.so';nm=Path(labels['initializer_symbols']['log'])
    audit=verify_binding(proxy.read_text(),nm.read_text())
    environment=saved_environment(labels['initializer_symbols']['argv'])
    generated=[proxy,extension,nm,original/'build/CMakeCache.txt',original/'build/CMakeFiles/_pythonlm.dir/link.txt',original/'build/compile_commands.json']
    inputs=dict(build_plan['input_SHA256'])
    for relative in [BUILD_PLAN,BUILD_RESULT,'results/isosplicer_lm_cpu_build_v1_exit.json','runs/lm_cpu_build_v1.log',
                     'scripts/validate_lm_cpu_binding.py','scripts/probe_lm_direct_import.py',
                     'scripts/run_lm_binding_validation.sh','tests/test_lm_binding_validation.py']:
        inputs[relative]=digest(ROOT/relative)
    dynamic=subprocess.run([build_plan['host_tools']['readelf']['path'],'-d',str(extension)],capture_output=True,text=True,check=True,timeout=10).stdout
    if re.search(r'(libcuda|libcudart|libmpi)',dynamic,re.I):raise ValueError('Unexpected CUDA/MPI dependency')
    plan={'schema':'vhcell.lm_postbuild_binding_plan.v1','status':'DRAFT_ROOT_PEER_REVIEW_REQUIRED',
        'action':'validate_existing_binding_and_one_direct_import','input_SHA256':inputs,
        'original_build_prefix':str(original),'original_build_tree':tree_fingerprint(original),
        'proxy':str(proxy),'extension':str(extension),'saved_nm_log':str(nm),'static_binding_audit':audit,
        'generated_files':[{'path':str(p),'bytes':p.stat().st_size,'SHA256':digest(p)} for p in generated],
        'python':result['evidence']['required_cache']['PYTHON_EXECUTABLE'],
        'environment':environment,'extension_dynamic_metadata':dynamic,
        'fixed_private_prefixes':build_plan['fixed_private_prefixes']+[str(original)],
        'new_private_file_cap_bytes':16*MIB,'combined_private_file_cap_bytes':384*MIB,
        'minimum_MemAvailable_bytes':6*GIB,'minimum_root_tmpfs_free_bytes':GIB,
        'project_cap_bytes':GIB,'other_durable_reserve_bytes':3*MIB,
        'aggregate_process_RSS_cap_bytes':2*GIB,'process_address_space_bytes':2*GIB,
        'work_wall_seconds':45,'outer_wall_seconds':60,'command_log_cap_bytes':MIB,
        'maximum_current_durable_output_bytes':128*1024,
        'durable_result':'results/isosplicer_lm_binding_validation_v1.json',
        'new_prefix_writes_only':True,'configure_rebuild_install_pyLM_h5py_SSA_allowed':False,
        'automatic_retry_or_source_patch_allowed':False,
        'runtime_identity_scope':'Observed loaded-file paths/device/inode/digests from one direct-import worker. Host and borrowed library identities are measured, not claimed standalone historical environment reproduction.'}
    authenticate(plan);body=json.dumps(plan,indent=2)+'\n'
    if len(body.encode())>64*1024:raise ValueError('Postbuild draft size cap')
    with Path(output).open('x') as handle:handle.write(body)
    print(json.dumps({'draft':str(output),'SHA256':digest(output),'input_pins':len(inputs),'static_audit':audit}))


def execute(protocol,expected):
    plan=read(protocol);require_frozen(plan,digest(protocol),expected);authenticate(plan)
    if plan['environment']['HOME']!=os.environ.get('HOME'):raise ValueError('Original HOME differs')
    result_path=ROOT/plan['durable_result']
    if result_path.exists():raise ValueError('Fresh postbuild result required')
    old=load('lm_build_helpers',ROOT/'scripts/build_lm_cpu.py');watchdog=load('lm_owned_watchdog',ROOT/'scripts/supervise_lm_payloads.py')
    started=time.monotonic();private=None;failure=None;command=None;probe_receipt=None
    os.umask(0o077);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});resource.setrlimit(resource.RLIMIT_AS,(plan['process_address_space_bytes'],)*2)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    def guard():
        if digest(protocol)!=expected:raise ValueError('Frozen postbuild protocol changed')
        if time.monotonic()-started>plan['work_wall_seconds']:raise TimeoutError('Postbuild work deadline')
        mem=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
        if mem<plan['minimum_MemAvailable_bytes'] or min(shutil.disk_usage(ROOT).free,shutil.disk_usage('/run/user/1000').free)<GIB:raise RuntimeError('RAM/root/tmpfs free floor')
        project=sum(x.stat().st_size for x in ROOT.rglob('*') if x.is_file())
        if project+plan['other_durable_reserve_bytes']+128*1024>=GIB:raise RuntimeError('Durable project reserve')
        count=old.private_bytes(private) if private else 0
        if count>plan['new_private_file_cap_bytes'] or count+sum(old.private_bytes(p) for p in plan['fixed_private_prefixes'])>plan['combined_private_file_cap_bytes']:raise RuntimeError('Combined private byte cap')
        rss=0
        for row in watchdog.owned_descendants()+[{'pid':os.getpid()}]:
            try:rss+=next(int(x.split()[1])*1024 for x in (Path('/proc')/str(row['pid'])/'status').read_text().splitlines() if x.startswith('VmRSS:'))
            except (FileNotFoundError,StopIteration):pass
        if rss>plan['aggregate_process_RSS_cap_bytes']:raise RuntimeError('Owned RSS cap')
    try:
        guard();private=Path(tempfile.mkdtemp(prefix='vhcell-lm-binding-',dir='/run/user/1000'));private.chmod(0o700)
        for name in ['modules','logs','tmp','cache','config','matplotlib']:(private/name).mkdir(mode=0o700)
        for source in [plan['proxy'],plan['extension']]:old.readonly_alias(private/'modules'/Path(source).name,source,private,[plan['original_build_prefix']])
        environment=dict(plan['environment']);environment.update(TMPDIR=str(private/'tmp'),XDG_CACHE_HOME=str(private/'cache'),XDG_CONFIG_HOME=str(private/'config'),MPLCONFIGDIR=str(private/'matplotlib'),PYTHONPATH=str(private/'modules')+os.pathsep+environment['PYTHONPATH'])
        worker_output=private/'direct_import.json';log=private/'logs/direct_import.log'
        argv=['/usr/bin/env','-i']+[k+'='+v for k,v in sorted(environment.items())]+[plan['python'],str(ROOT/'scripts/probe_lm_direct_import.py'),
            '--output',str(worker_output),'--prefix',str(Path(plan['python']).parent.parent),'--proxy',plan['proxy'],'--extension',plan['extension']]
        os.chdir(private)
        command=watchdog.supervised(argv,log,wall_seconds=max(0,plan['work_wall_seconds']-(time.monotonic()-started)),probe=guard,log_cap=plan['command_log_cap_bytes'])
        if not command['passed']:raise RuntimeError('Direct import worker failed')
        body=read(worker_output)
        if not body['passed'] or body['h5py_imported'] or body['pyLM_imported']:raise ValueError('Direct import evidence failed')
        probe_receipt={'path':str(worker_output),'bytes':worker_output.stat().st_size,'SHA256':digest(worker_output),'loaded_files':len(body['loaded_files_after']),'new_loaded_files':len(body['new_loaded_paths'])}
        guard()
    except Exception as error:failure={'type':type(error).__name__,'message':str(error)}
    finally:
        integrity=True
        try:
            authenticate(plan)
            if digest(protocol)!=expected:raise ValueError('Postbuild protocol changed at exit')
        except Exception as error:
            integrity=False
            if failure is None:failure={'type':'IntegrityError','message':str(error)}
            else:failure['exit_integrity_error']=str(error)
        result={'schema':'vhcell.lm_postbuild_binding_result.v1','passed':failure is None,'failure':failure,
            'protocol_SHA256':expected,'private_prefix':str(private) if private else None,
            'wall_seconds':time.monotonic()-started,'command':command,'direct_import_receipt':probe_receipt,
            'exit_input_authentication_and_original_build_tree_unchanged':integrity,
            'source_or_original_build_writes_attempted':False,'rebuild_install_pyLM_h5py_or_SSA_executed':False}
        body=json.dumps(result,indent=2)+'\n'
        if len(body.encode())>80*1024:raise RuntimeError('Postbuild durable result cap')
        with result_path.open('x') as handle:handle.write(body)
        print(json.dumps({'passed':failure is None,'result':str(result_path),'SHA256':digest(result_path)}),flush=True)
    if failure:raise SystemExit(1)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','run']);parser.add_argument('--output',type=Path);parser.add_argument('--protocol',type=Path);parser.add_argument('--protocol-sha');args=parser.parse_args()
    if Path.cwd().resolve()!=ROOT:raise ValueError('Remote project root required')
    if args.command=='prepare':
        if args.output is None:raise ValueError('Draft output required')
        prepare(args.output)
    else:
        if args.protocol is None or not args.protocol_sha:raise ValueError('Frozen protocol/hash required')
        execute(args.protocol,args.protocol_sha)


if __name__=='__main__':main()
