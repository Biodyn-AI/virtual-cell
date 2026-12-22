#!/usr/bin/env python3
"""Stream one pinned humanME CSV to check expression-machinery HGNC membership.

CSV syntax is parsed, but only the authoritative HGNC_ID and archive-index
fields supply evidence. No sequence, symbol, isoform, rate or outcome is used.
"""

from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from vhcell.sequence_composition import DigestingReader

EXPECTED_FIELDS = ['', 'HGNC_ID', 'PREMRNA_SEQ', 'MRNA_SEQ', 'PROTEIN_SEQ', 'POLYA_LENGTH',
    'N_EXONS', 'TMD', 'SP', 'DSB', 'GPI', 'OG', 'NG', 'ALPHA_M', 'ALPHA_P', 'PTR',
    'LOCATION', 'Machinery', 'Source', 'Status', 'GENE_SYMBOL', 'GeneID', 'ENSG_ID',
    'ENST_ID', 'ENSP_ID', 'REFT_ID', 'REFP_ID', 'UNIPROT_ID']
CSV_URL = 'https://zenodo.org/records/20453308/files/recon2_2_only_psim.csv?download=1'
CSV_BYTES = 116672837
CSV_MD5 = '2e78fce18ae4b840a5fbda95e4e7fac6'
REQUIRED_URL = ('https://raw.githubusercontent.com/hmbaghdassarian/human_me_data/'
    '5201d23f2738dd9d52162831cf79bb1b8a5692b9/build/machinery/expression_machinery.txt')
REQUIRED_BYTES = 7550
REQUIRED_SHA256 = '63832847fd6b75a3b61b6a93daf5c8a952ed87395a517e3a6daf6afe6c0acab9'
REQUIRED_MD5 = 'd83ea5165aeae72143745eeb1feeef79'
HGNC_PATTERN = re.compile(r'HGNC:[1-9][0-9]*')
INDEX_PATTERN = re.compile(r'0|[1-9][0-9]*')
OUTPUT_CAP = 100*1024
RESERVE = 4*1024**2


def project_hgnc_membership(text_stream, required_ids):
    """Project exact identity fields; preserve duplicates instead of choosing."""
    required_ids = tuple(required_ids)
    if (not required_ids or len(set(required_ids)) != len(required_ids)
            or any(not isinstance(gene,str) or not HGNC_PATTERN.fullmatch(gene) for gene in required_ids)):
        raise ValueError('A nonempty canonical, unique required HGNC list is mandatory')
    reader = csv.reader(text_stream)
    if next(reader,None) != EXPECTED_FIELDS:
        raise ValueError('Pinned authoritative HGNC_ID/index CSV schema missing or changed')
    membership = {gene:[] for gene in sorted(required_ids)}
    hgnc_occurrences, index_occurrences = defaultdict(list), defaultdict(list)
    records = 0
    for record_index, fields in enumerate(reader):
        if len(fields) != len(EXPECTED_FIELDS):
            raise ValueError('Malformed CSV record width; no missing-gene claim accepted')
        archive_index, hgnc = fields[:2]
        if not INDEX_PATTERN.fullmatch(archive_index) or not HGNC_PATTERN.fullmatch(hgnc):
            raise ValueError('Missing or noncanonical authoritative HGNC/index field')
        hgnc_occurrences[hgnc].append(record_index)
        index_occurrences[archive_index].append(record_index)
        if hgnc in membership:
            membership[hgnc].append({'record_index':record_index,'archive_index':archive_index})
        records += 1
    hgnc_duplicates = {gene:indices for gene,indices in sorted(hgnc_occurrences.items()) if len(indices)>1}
    index_duplicates = {index:indices for index,indices in sorted(index_occurrences.items()) if len(indices)>1}
    missing = [gene for gene,hits in membership.items() if not hits]
    required_duplicates = [gene for gene,hits in membership.items() if len(hits)>1]
    return {'csv_records_seen':records,'distinct_archive_HGNC_IDs':len(hgnc_occurrences),
        'required_HGNC_ID_count':len(required_ids),'required_membership':membership,
        'required_present_count':len(required_ids)-len(missing),'missing_required_HGNC_IDs':missing,
        'required_duplicate_HGNC_IDs':required_duplicates,'all_HGNC_duplicates':hgnc_duplicates,
        'archive_index_duplicates':index_duplicates,
        'all_required_present_once':not missing and not required_duplicates and not index_duplicates}


def integrity_checked_projection(source, required_ids, expected_bytes, expected_md5, timeout_seconds):
    """Do not return membership evidence until every source byte is hashed."""
    started = time.monotonic()
    digesting = DigestingReader(source,expected_bytes,timeout_seconds)
    csv.field_size_limit(32*1024**2)
    with io.TextIOWrapper(io.BufferedReader(digesting,buffer_size=65536),
                          encoding='utf-8-sig',newline='') as text:
        membership = project_hgnc_membership(text,required_ids)
    if (digesting.bytes_read != expected_bytes or digesting.md5.hexdigest() != expected_md5):
        raise ValueError('Full archive byte-count/MD5 integrity gate failed')
    if time.monotonic()-started > timeout_seconds:
        raise TimeoutError('Complete membership scan exceeded its deadline')
    return {'membership':membership,'integrity':{'bytes_streamed':digesting.bytes_read,
        'md5':digesting.md5.hexdigest(),'sha256':digesting.sha256.hexdigest(),
        'publisher_md5_verified':True,'all_bytes_hashed':True,'full_csv_retained':False}}


def read_required_machinery():
    """The small pinned source list also matches the archive's published MD5."""
    request = urllib.request.Request(REQUIRED_URL,headers={'Range':'bytes=0-7549','Accept-Encoding':'identity'})
    with urllib.request.urlopen(request,timeout=30) as response:
        raw = response.read(REQUIRED_BYTES+1)
    if (len(raw) != REQUIRED_BYTES or hashlib.sha256(raw).hexdigest() != REQUIRED_SHA256
            or hashlib.md5(raw).hexdigest() != REQUIRED_MD5):
        raise ValueError('Pinned required expression-machinery source changed')
    genes = raw.decode('utf-8').splitlines()
    if len(genes) != 705 or len(set(genes)) != 705 or any(not HGNC_PATTERN.fullmatch(gene) for gene in genes):
        raise ValueError('Required expression-machinery list is not the705 canonical unique HGNC IDs')
    return genes


def main():
    started = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    output = root/'results/human_me_machinery_closure_v1.json'
    if output.exists():
        raise ValueError('Fresh receipt required; refuse another source pass or overwritten evidence')
    size_before = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    free_before = shutil.disk_usage(root).free
    if size_before+OUTPUT_CAP+RESERVE >= 1024**3 or free_before-OUTPUT_CAP <= 1024**3:
        raise RuntimeError('Conservative project4MiBreserve/free-disk guard failed')
    code_paths = ['scripts/audit_human_me_machinery.py','tests/test_human_me_machinery.py',
                  'src/vhcell/sequence_composition.py']
    code_hashes = {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in code_paths}
    genes = read_required_machinery()
    print('Authenticated705 required HGNC IDs; streaming pinned CSV once without retention',flush=True)
    request = urllib.request.Request(CSV_URL,headers={'Accept-Encoding':'identity'})
    with urllib.request.urlopen(request,timeout=30) as response:
        length = response.headers.get('Content-Length')
        if length is not None and int(length) != CSV_BYTES:
            raise ValueError('Archive HTTP byte count differs from pinned source')
        projection = integrity_checked_projection(response,genes,CSV_BYTES,CSV_MD5,
                                                  300-(time.monotonic()-started))
    if any(hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest for name,digest in code_hashes.items()):
        raise ValueError('Audited extraction code changed during the source pass')
    report = {'schema_version':1,'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'scope':'Exact HGNC-ID expression-machinery membership only; construction metadata, no model execution.',
        'passed_integrity_and_metadata_extraction':True,
        'human_me_commit':'6ec2a38d6983d1aa7977284ff23c5f45b57f5377',
        'required_machinery_source':{'url':REQUIRED_URL,'bytes':REQUIRED_BYTES,
            'sha256':REQUIRED_SHA256,'md5':REQUIRED_MD5,'publisher_archive_md5_matches':True},
        'archive':{'url':CSV_URL,'record_doi':'10.5281/zenodo.20453308','license':'CC-BY-4.0',
            'publisher_bytes':CSV_BYTES,'publisher_md5':CSV_MD5,
            'attribution':'Hratch Baghdassarian, Human ME-Model Input Data, Zenodo20453308'},
        **projection,
        'policy':{'identity_fields':['HGNC_ID','unnamed archive index'],
            'symbol_or_Ensembl_matching_used':False,'nonidentity_fields_used_as_evidence':False,
            'full_sequences_retained':False,'isoform_assignments':0,'Gold_fetched':False,
            'source_or_native_models_modified':False,'model_built_or_solved':False,
            'metabolic_plus_expression_closure_or_sequence_validity_established':False,
            'direct_builder_ready':False},
        'input_and_code_sha256':code_hashes,'runtime_seconds':time.monotonic()-started,
        'resource_guard':{'project_bytes_including_file_symlink_targets_before':size_before,
            'free_bytes_before':free_before,'retained_output_cap_bytes':OUTPUT_CAP,
            'project_cap_bytes':1024**3,'reserved_headroom_bytes':RESERVE,
            'full_CSV_disk_bytes':0},
        'environment':{'python':sys.version,'new_dependencies':[]}}
    raw = (json.dumps(report,indent=2,allow_nan=False)+'\n').encode()
    size_now = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    if (len(raw)>OUTPUT_CAP or size_now+len(raw)+RESERVE >= 1024**3
            or shutil.disk_usage(root).free-len(raw) <= 1024**3
            or time.monotonic()-started>300):
        raise RuntimeError('Final output/runtime/resource guard failed; no accepted receipt written')
    output.write_bytes(raw)
    print(json.dumps({'output':str(output),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),
        'required_present_count':projection['membership']['required_present_count'],
        'required_missing_count':len(projection['membership']['missing_required_HGNC_IDs']),
        'all_required_present_once':projection['membership']['all_required_present_once'],
        'runtime_seconds':report['runtime_seconds']}),flush=True)


if __name__ == '__main__':
    main()
