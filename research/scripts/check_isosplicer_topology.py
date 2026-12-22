"""Register/check source topology on the accepted table; no Excel or LM IO."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time

import pandas as pd
from vhcell.isosplicer_topology import SOURCE_SHA256, topology_from_table

ROOT=Path(__file__).resolve().parents[1]
SOURCE='artifacts/isosplicer_source_v1/model/isosplicer.py'
GENE='runs/isosplicer_gtf_stream_v5/gene_rows.json'
GENE_SHA256='d5c25cceff47bee926ed2340aba160f512623623dad2454607f45449efd4e8a5'
PHASE='results/resource_budget_phase_v4.json'
PHASE_SHA256='ae60cddd74f01eff9e15a57dfd382d2a8f022bece7686d2fcb6264020f2c1e73'
LIMITS={'CPU_affinity_count':1,'CPU_seconds':30,'external_wall_seconds':60,'external_kill_after_seconds':5,
        'RAM_bytes':256*1024**2,'retained_output_bytes':128*1024,
        'maximum_project_path_visible_bytes':1024**3,'minimum_filesystem_free_bytes':1024**3}
DEPENDENCIES=[SOURCE,GENE,PHASE,'scripts/check_isosplicer_topology.py','src/vhcell/isosplicer_topology.py',
    'tests/test_isosplicer_topology.py','tests/test_isosplicer_topology_run.py','scripts/run_python.py',
    'src/vhcell/__init__.py','requirements.lock.txt','pyproject.toml',
    'results/isosplicer_source_acquisition_v1.json','models/isosplicer_gtf_stream_protocol_v5.json',
    'results/isosplicer_gtf_saved_independent_review_v5.json']
EXPECTED={'gene_length_nt':5742,'sites_nt':[277,497,646,1289,1557,1907,2032,2169,2378,2651,2735,2839],
    'site_labels':list('AaBbCcDdEeFf'),
    'isoform_label_sets':[list('AaBbCcDdEeFf'),list('AaBcDdEeFf')],
    'allowed_splice_pairs':[['A','a'],['B','b'],['B','c'],['C','c'],['D','d'],['E','e'],['F','f']],
    'defined_species':['m_SRSF6_AaBbCcDdEeFf','m_SRSF6_AaBcDdEeFf']}


def digest(content):return hashlib.sha256(content).hexdigest()


def path_for(name):
    path=ROOT/name
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT):raise ValueError('Project-local nonalias path required')
    return path


def authenticate(pins):
    for name,expected in pins.items():
        if digest(path_for(name).read_bytes())!=expected:raise ValueError('Input identity changed: '+name)


def usage():
    authenticate({PHASE:PHASE_SHA256})
    phase=json.loads(path_for(PHASE).read_text())
    visible=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
    if (visible+phase['reserved_future_output_bytes']>=LIMITS['maximum_project_path_visible_bytes']
            or free-LIMITS['retained_output_bytes']<=LIMITS['minimum_filesystem_free_bytes']):
        raise ValueError('Phase4 project/free-space guards failed')
    return {'project_path_visible_bytes':visible,'filesystem_free_bytes':free}


def validate_plan(plan):
    if (plan.get('schema_version')!=1 or plan.get('status')!='FROZEN_FOR_REVIEW_NOT_EXECUTED'
            or plan.get('source_sha256')!=SOURCE_SHA256 or plan.get('gene_sha256')!=GENE_SHA256
            or plan.get('limits')!=LIMITS or not plan.get('input_sha256')
            or plan.get('actual_Excel_IO_authorized') is not False or plan.get('native_engine_authorized') is not False):
        raise ValueError('Exact table/source pins and table-only limits required')


def prepare(output):
    resources=usage();authenticate({SOURCE:SOURCE_SHA256,GENE:GENE_SHA256})
    pins={name:digest(path_for(name).read_bytes()) for name in DEPENDENCIES};authenticate(pins)
    plan={'schema_version':1,'status':'FROZEN_FOR_REVIEW_NOT_EXECUTED','registered_utc':datetime.now(timezone.utc).isoformat(),
        'source_sha256':SOURCE_SHA256,'gene_sha256':GENE_SHA256,'input_sha256':pins,'limits':LIMITS,'resources_before':resources,
        'actual_Excel_IO_authorized':False,'native_engine_authorized':False,'expected_source_geometry':EXPECTED,
        'scope':'Five unchanged AST-selected source functions, no top-level imports; authenticated DataFrame deep copy replaces exactly two read_excel calls; defineSpecies records names only.',
        'observations':'Length, sites, labels, source mRNAV formula, per-source isoform topology multiplicity and allowed pairs; reporting sorts unordered source sets without selecting a biological isoform.',
        'expected_derivation':'Independent arithmetic on the authenticated source exons: remove gene endpoints, source 5P uppercase/3P lowercase labeling; extra NR exon1289:1557 yields B-b-C-c instead of NM B-c.',
        'not_claimed':['Historical workbook bytes','Actual XLSX IO','Native LM or SSA','Kinetic parameter correctness','Cell-specific isoform expression','Metabolic resource balance'],
        'context':'Release109 annotation references NM_006275.5/NR_034009.1 only. No MCF7/MCF10A/hypoxia parameter branch is loaded.',
        'license':'Selected unchanged source definitions: Code and Data, Zane Thornburg, Zenodo20496770, CC BY4.0; exact GitHub-matching archived source receipt pinned.',
        'test_first':'Missing module/driver failures preceded implementation; +/- skip-exon and duplicate-row synthetic tables exercise exact source functions with no engine.',
        'execution_gate':'Root and independent review before accepted-table execution; no network/installation/parameter/native calls.'}
    validate_plan(plan)
    with path_for(output).open('x') as stream:json.dump(plan,stream,indent=2,allow_nan=False);stream.write('\n')
    return {'protocol':output,'sha256':digest(path_for(output).read_bytes()),'source_function_calls':0,'network_calls':0}


def run(protocol,protocol_sha,output):
    authenticate({protocol:protocol_sha});plan=json.loads(path_for(protocol).read_text());validate_plan(plan)
    if set(plan['input_sha256'])!=set(DEPENDENCIES) or plan.get('expected_source_geometry')!=EXPECTED:
        raise ValueError('Exact complete dependencies and source-only expectations required')
    authenticate(plan['input_sha256']);before=usage();destination=path_for(output)
    if destination.exists():raise ValueError('Fresh output directory required')
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_CPU,(30,35));resource.setrlimit(resource.RLIMIT_AS,(LIMITS['RAM_bytes'],)*2)
    started=time.monotonic()
    gene=json.loads(path_for(GENE).read_text())
    if gene.get('passed') is not True or gene.get('transcript_ids')!=['NM_006275.5','NR_034009.1'] or len(gene['rows'])!=14:
        raise ValueError('Exact accepted SRSF6 source table required')
    checked=topology_from_table(path_for(SOURCE).read_bytes(),pd.DataFrame(gene['rows']),gene_id='SRSF6')
    for key,expected in EXPECTED.items():
        if checked[key]!=expected:raise ValueError('Independent topology expectation failed: '+key)
    authenticate(plan['input_sha256']);authenticate({protocol:protocol_sha})
    checked['execution']={'protocol':protocol,'protocol_sha256':protocol_sha,'input_sha256':plan['input_sha256'],
        'resources_before':before,'resources_after':usage(),'elapsed_seconds':time.monotonic()-started,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'consumed_table_rows':len(gene['rows']),
        'table_hash_from_accepted_source':gene['source_row_table_sha256'],'kinetic_parameter_workbooks_read':0}
    encoded=(json.dumps(checked,indent=2,allow_nan=False)+'\n').encode()
    if len(encoded)>LIMITS['retained_output_bytes']:raise ValueError('Output budget exceeded')
    destination.mkdir()
    with (destination/'topology.json').open('xb') as stream:stream.write(encoded)
    return {'passed':True,'artifact':output+'/topology.json','sha256':digest(encoded)}


def main():
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    prep=commands.add_parser('prepare');prep.add_argument('--output',required=True)
    execute=commands.add_parser('run')
    for name in ['protocol','protocol-sha','output']:execute.add_argument('--'+name,required=True)
    args=parser.parse_args()
    print(json.dumps(prepare(args.output) if args.command=='prepare' else run(args.protocol,args.protocol_sha,args.output)))


if __name__=='__main__':main()
