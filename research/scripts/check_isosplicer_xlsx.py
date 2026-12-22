"""Register/run actual XLSX IO through unchanged source topology functions."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime,timezone
import hashlib
import importlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import resource
import shutil
import sys
from types import SimpleNamespace
import zipfile

import pandas as pd
from vhcell.isosplicer_topology import selected_functions
from vhcell.isosplicer_xlsx import check_consumed_roundtrip,canonical_topology

ROOT=Path(__file__).resolve().parents[1]
SOURCE='artifacts/isosplicer_source_v1/model/isosplicer.py'
SOURCE_SHA='b23eb6bf91966e28e660db0955b1bfbea760a5a6c6ba919e7b4bcd33f25774d2'
GENE='runs/isosplicer_gtf_stream_v5/gene_rows.json'
GENE_SHA='d5c25cceff47bee926ed2340aba160f512623623dad2454607f45449efd4e8a5'
TOPOLOGY='runs/isosplicer_topology_v1/topology.json'
TOPOLOGY_SHA='a3d7998277aed0a127cdd294a5c97187b5a8212284e93238088e1faef6a813f3'
STAGE='results/isosplicer_lm_payload_stage_v1.json'
STAGE_SHA='c4ea795702157a38c07fd5e84544e45a2a25e583ff3106924616619a7fcaa00c'
WHEELS={
 '/run/user/1000/vhcell-lm-payloads-32884fxb/archives/wheel_openpyxl.wheel':'5282c12b107bffeef825f4617dc029afaf41d0ea60823bbb665ef3079dc79de2',
 '/run/user/1000/vhcell-lm-payloads-32884fxb/archives/wheel_et-xmlfile.wheel':'7a91720bc756843502c3b7504c77b8fe44217c85c537d85037f0f536151b2caa'}
PRIVATE=Path('/run/user')/str(os.getuid())/'vhcell-isosplicer-xlsx-v1'
PHASE='results/resource_budget_phase_v4.json'
PHASE_SHA='ae60cddd74f01eff9e15a57dfd382d2a8f022bece7686d2fcb6264020f2c1e73'
LIMITS={'CPU_affinity_count':1,'CPU_seconds':30,'external_wall_seconds':60,'external_kill_after_seconds':5,
 'maximum_private_workbook_bytes':65536,'maximum_durable_job_bytes':131072,
 'maximum_project_path_visible_bytes':1024**3,'minimum_filesystem_free_bytes':1024**3}
DEPENDENCIES=[SOURCE,GENE,TOPOLOGY,STAGE,PHASE,*WHEELS,'scripts/check_isosplicer_xlsx.py','src/vhcell/isosplicer_xlsx.py',
 'src/vhcell/isosplicer_topology.py','tests/test_isosplicer_xlsx.py','tests/test_isosplicer_xlsx_run.py',
 'scripts/run_python.py','src/vhcell/__init__.py','requirements.lock.txt','pyproject.toml',
 'results/isosplicer_source_acquisition_v1.json','results/isosplicer_topology_saved_independent_review_v1.json',
 'results/isosplicer_lm_payload_saved_independent_review_v1.json']


def digest(raw):return hashlib.sha256(raw).hexdigest()


def path_for(name):
    path=Path(name) if Path(name).is_absolute() else ROOT/name
    if path.is_symlink() or (Path(name).is_absolute() and name not in WHEELS) or (not Path(name).is_absolute() and not path.resolve().is_relative_to(ROOT)):
        raise ValueError('Exact wheel or project-local nonalias path required')
    return path


def authenticate(pins):
    for name,expected in pins.items():
        if digest(path_for(name).read_bytes())!=expected:raise ValueError('Registered input changed: '+name)


def usage():
    authenticate({PHASE:PHASE_SHA});phase=json.loads(path_for(PHASE).read_text())
    visible=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
    if visible+phase['reserved_future_output_bytes']>=1024**3 or free-LIMITS['maximum_durable_job_bytes']<=1024**3:
        raise ValueError('Phase4 project/free floor failed')
    return {'project_path_visible_bytes':visible,'filesystem_free_bytes':free}


def wheel_metadata():
    authenticate(WHEELS);authenticate({STAGE:STAGE_SHA});stage=json.loads(path_for(STAGE).read_text());items={x['private_archive_path']:x for x in stage['artifacts']}
    checked=[]
    for name,expected in WHEELS.items():
        if items[name]['download']['SHA256']!=expected:raise ValueError('Publisher-authenticated stage linkage required')
        with zipfile.ZipFile(name) as archive:
            if any(x.endswith(('.so','.pyd','.dll','.dylib')) for x in archive.namelist()):raise ValueError('Only pure-Python Excel wheels authorized')
            notices=[x for x in archive.namelist() if 'licence' in x.lower() or 'license' in x.lower()]
            checked.append({'archive':name,'sha256':expected,'notices_sha256':{x:digest(archive.read(x)) for x in notices},'binary_members':0})
    return checked


def validate_plan(plan):
    if (plan.get('schema_version')!=1 or plan.get('status')!='FROZEN_FOR_REVIEW_NOT_EXECUTED' or not plan.get('input_sha256')
        or plan.get('limits')!=LIMITS or plan.get('source_sha256')!=SOURCE_SHA or plan.get('gene_sha256')!=GENE_SHA
        or plan.get('topology_sha256')!=TOPOLOGY_SHA or plan.get('wheel_sha256')!=WHEELS
        or plan.get('actual_read_excel_calls')!=2 or plan.get('native_engine_authorized') is not False):
        raise ValueError('Exact source/two-read/table-only registration required')


def prepare(output):
    before=usage();authenticate({SOURCE:SOURCE_SHA,GENE:GENE_SHA,TOPOLOGY:TOPOLOGY_SHA})
    wheels=wheel_metadata();pins={name:digest(path_for(name).read_bytes()) for name in DEPENDENCIES};authenticate(pins)
    plan={'schema_version':1,'status':'FROZEN_FOR_REVIEW_NOT_EXECUTED','registered_utc':datetime.now(timezone.utc).isoformat(),
        'input_sha256':pins,'limits':LIMITS,'source_sha256':SOURCE_SHA,'gene_sha256':GENE_SHA,'topology_sha256':TOPOLOGY_SHA,
        'wheel_sha256':WHEELS,'wheel_notice_metadata':wheels,'actual_read_excel_calls':2,'native_engine_authorized':False,
        'packages':{name:version(name) for name in ['pandas','numpy']},'private_engine_versions':{'openpyxl':'3.1.5','et_xmlfile':'2.0.0'},
        'resources_before':before,'scope':'One new semantic SRSF6.xlsx from accepted14-row table; same five source AST functions and two actual default pandas.read_excel calls; recording species names only.',
        'writer':'pandas.to_excel(index=False,engine=openpyxl). Whole original-author workbook bytes/environment are not claimed.',
        'import_contract':'Only the two authenticated existing wheel archives are temporarily prepended to this child process sys.path; no extraction/install/native model or global environment changes.',
        'checks':['Exact integer Start/End and literal Feature/Strand/exon transcript identities/order; native gene-row NA→missing conversion recorded explicitly.',
            'All eight canonical topology fields exactly match accepted topology; multiplicities retained, set-derived report order canonicalized only.',
            'Source/wheel/accepted-artifact hashes before/after, original DataFrame unchanged, two real source reads and no parameter/rate/LM/SSA call.',
            'Private workbook<=64KiB mode0600; durable job<=128KiB; oneCPU30CPU/60wall+5kill and phase4 guards.'],
        'context':'Release109 annotation only; no MCF7/MCF10A expression mixture or kinetic parameter branch assigned.',
        'licenses':'Model source CC BY4.0/Zane Thornburg/Zenodo20496770; openpyxlMIT; et_xmlfileMIT plus preserved Python licence notice. Complete notices stay in authenticated archives.',
        'engine_imports_or_Excel_IO_during_preparation':0,'execution_gate':'Independent/root review before one bounded actual-package/IO conformance run.'}
    validate_plan(plan)
    with path_for(output).open('x') as stream:json.dump(plan,stream,indent=2,allow_nan=False);stream.write('\n')
    return {'protocol':output,'sha256':digest(path_for(output).read_bytes()),'engine_or_Excel_calls':0}


def private_excel_imports():
    if any(name in sys.modules for name in ['openpyxl','et_xmlfile']):raise ValueError('Fresh private Excel module imports required')
    saved=list(sys.path);sys.path[:0]=list(WHEELS)
    try:
        et=importlib.import_module('et_xmlfile');engine=importlib.import_module('openpyxl')
        paths={'openpyxl':str(engine.__file__),'et_xmlfile':str(et.__file__)}
        for name,module in [('openpyxl',engine),('et_xmlfile',et)]:
            archive=next(path for path in WHEELS if Path(path).name==('wheel_openpyxl.wheel' if name=='openpyxl' else 'wheel_et-xmlfile.wheel'))
            if not str(module.__file__).startswith(archive+'/') or module.__version__!=('3.1.5' if name=='openpyxl' else '2.0.0'):
                raise ValueError('Exact private wheel import provenance required')
        return paths
    finally:sys.path[:]=saved


def run(protocol,protocol_sha,output):
    authenticate({protocol:protocol_sha});plan=json.loads(path_for(protocol).read_text());validate_plan(plan)
    if set(plan['input_sha256'])!=set(DEPENDENCIES):raise ValueError('Complete exact runtime pins required')
    authenticate(plan['input_sha256']);before=usage()
    if plan['packages']!={name:version(name) for name in plan['packages']}:raise ValueError('Shared package versions changed')
    destination=path_for(output)
    if destination.exists() or PRIVATE.exists():raise ValueError('Fresh durable/private workbook paths required')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});resource.setrlimit(resource.RLIMIT_CPU,(30,35))
    destination.mkdir();PRIVATE.mkdir(mode=0o700);workbook=PRIVATE/'SRSF6.xlsx'
    try:
        imported=private_excel_imports();gene=json.loads(path_for(GENE).read_text());expected=json.loads(path_for(TOPOLOGY).read_text())
        if gene.get('passed') is not True or len(gene['rows'])!=14:raise ValueError('Accepted source table required')
        original=pd.DataFrame(gene['rows']);snapshot=original.copy(deep=True)
        original.to_excel(workbook,index=False,engine='openpyxl');os.chmod(workbook,0o600)
        if workbook.stat().st_size>LIMITS['maximum_private_workbook_bytes']:raise ValueError('Workbook byte cap exceeded')
        workbook_sha=digest(workbook.read_bytes());read_frames=[];read_paths=[];species=[]
        namespace,provenance=selected_functions(path_for(SOURCE).read_bytes(),expected_sha256=SOURCE_SHA)
        if provenance!=expected['source_function_provenance']:raise ValueError('Exact accepted source AST provenance required')
        def source_reader(path,*args,**kwargs):
            if Path(path)!=workbook or args or kwargs:raise ValueError('Only the two original default workbook reads are authorized')
            frame=pd.read_excel(path);read_paths.append(str(path));read_frames.append(frame.copy(deep=True));return frame
        namespace['pd']=SimpleNamespace(read_excel=source_reader);genes={}
        with redirect_stdout(io.StringIO()) as printed:
            namespace['getGeneData'](str(PRIVATE)+'/', 'SRSF6',genes,mID=1)
            namespace['getIsoforms'](SimpleNamespace(defineSpecies=lambda names:species.extend(names)),genes,str(PRIVATE)+'/', 'SRSF6',mID=1)
        if read_paths!=[str(workbook)]*2:raise ValueError('Exactly two actual source read_excel calls required')
        read_checks=[check_consumed_roundtrip(original,frame) for frame in read_frames]
        actual=canonical_topology(genes['SRSF6'],species)
        for key,value in actual.items():
            if expected[key]!=value:raise ValueError('Accepted source topology mismatch: '+key)
        pd.testing.assert_frame_equal(original,snapshot)
        if digest(workbook.read_bytes())!=workbook_sha:raise ValueError('Source reads changed the workbook')
        authenticate(plan['input_sha256']);authenticate({protocol:protocol_sha});after=usage()
        checked={'passed':True,'protocol_sha256':protocol_sha,'input_sha256':plan['input_sha256'],'packages':plan['packages'],
            'private_engine_versions':plan['private_engine_versions'],'private_module_paths':imported,'private_workbook':str(workbook),
            'workbook_sha256':workbook_sha,'workbook_bytes':workbook.stat().st_size,'workbook_mode':oct(workbook.stat().st_mode & 0o777),
            'actual_source_read_excel_calls':len(read_paths),'roundtrip_checks':read_checks,'topology':actual,'source_function_provenance':provenance,
            'source_print_bytes_discarded':len(printed.getvalue().encode()),'source_dataframe_unchanged':True,'resources_before':before,'resources_after':after,
            'native_LM_SSA_parameter_or_rate_calls':0,'historical_workbook_byte_identity_claimed':False,'cell_specific_isoform_expression_claimed':False}
        encoded=(json.dumps(checked,indent=2,allow_nan=False)+'\n').encode()
        if len(encoded)>32768:raise ValueError('Compact summary cap exceeded')
        with (destination/'summary.json').open('xb') as stream:stream.write(encoded)
        return {'passed':True,'summary':output+'/summary.json','sha256':digest(encoded)}
    except Exception as error:
        hashes_match=True
        try:authenticate(plan['input_sha256']);authenticate({protocol:protocol_sha})
        except Exception:hashes_match=False
        failure={'passed':False,'error_type':type(error).__name__,'error':str(error),'protocol_sha256':protocol_sha,
            'private_workbook':str(workbook) if workbook.exists() else None,'workbook_sha256':digest(workbook.read_bytes()) if workbook.exists() else None,
            'native_LM_SSA_parameter_or_rate_calls':0,'input_and_protocol_hashes_match_after_failure':hashes_match}
        with (destination/'failure.json').open('x') as stream:json.dump(failure,stream,indent=2,allow_nan=False);stream.write('\n')
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    prep=commands.add_parser('prepare');prep.add_argument('--output',required=True)
    exe=commands.add_parser('run')
    for name in ['protocol','protocol-sha','output']:exe.add_argument('--'+name,required=True)
    args=parser.parse_args();print(json.dumps(prepare(args.output) if args.command=='prepare' else run(args.protocol,args.protocol_sha,args.output)))
