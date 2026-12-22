"""One bounded versioned PIK3C2A record; reference encoding only, no models."""
import argparse
from datetime import datetime,timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import resource
import shutil
import time
import urllib.error
import urllib.request
from audit_pten_compatibility import parse_genbank,translate

ROOT=Path(__file__).resolve().parents[1]
PRIVATE=Path('/home/ubuntu/.cache/vhcell-pik3c2a-encoding-v1')
URL='https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NM_002645.4&rettype=gb&retmode=text'
AA='ACDEFGHIKLMNPQRSTVWY'
BUDGET='results/resource_budget_phase_v35.json'
BUDGET_SHA='f14301af86771d5ed05e1748feb163e3c8fffc0cf95cbf01ca1ed57a4e82737d'
EXPECTED={'RNA_accession':'NM_002645.4','protein_accession':'NP_002636.2','RNA_length':8428,'protein_length':1686,
 'DNA_sha256':'0093ceada881083a1bf6ac7ced23db05be6198cc9d7c31900bf2d971ba080b73',
 'RNA_U_sha256':'c40618d9a93f31df0537fc397c3f11410a6e9a5ea301307e0cc812ac59070aa2',
 'protein_sha256':'8dc8f36823d02a26a9acc53898083a85d53dc8fbc861e6adad3c44c19ac1b79b',
 'GeneID':5286,'taxon':9606,'CDS_including_stop_nt':5061,'coding_nt':5058}
SOURCE_CONTRACT={'url':URL,'maximum_requests':1,'body_limit':65536,'sentinel_bytes':1,'redirects':False,'automatic_retries':False}
LIMITS={'complete_phase_bytes':36864,'private_bytes':131072,'CPU_seconds':60,'whole_wall_seconds':90,'RSS_bytes':268435456}
APPROVALS=('results/pik3c2a_encoding_root_review_v1.json','results/pik3c2a_encoding_peer_review_v1.json')
ROOT_PRODUCER='code_history/review_pik3c2a_encoding_root_v1.py'
INPUTS=('scripts/audit_pik3c2a_encoding_v1.py','tests/test_pik3c2a_encoding_v1.py','docs/PIK3C2A_REFERENCE_ENCODING.md',
 'results/mane_sequence_audit.json','results/expression_sequence_audit.json','scripts/audit_pten_compatibility.py',BUDGET,ROOT_PRODUCER)
FIXED={'results/mane_sequence_audit.json':'d26e5eaeca07b06143e9094cb577bf9e8dea7bb25f13c27f4ec2085ff26b49f9',
 'results/expression_sequence_audit.json':'f90e8ae31f029c4aae2015d5a5b7e147b41a9005934fbfd81d98ea3ad67b9f9f',
 'scripts/audit_pten_compatibility.py':'d110f24bc4cd7164109b0be1fa4d82adb9448022ee809db2bba51c0067e82f60',BUDGET:BUDGET_SHA}
PHASE_FILES=(*INPUTS[:3],'models/pik3c2a_encoding_draft_v1.json','models/pik3c2a_encoding_v1.json',ROOT_PRODUCER,*APPROVALS,
 'results/pik3c2a_encoding_v1.json','results/pik3c2a_encoding_preservation_v1.json')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def shab(body):return hashlib.sha256(body).hexdigest()


def validate(text,rna,protein):
    lines=text.splitlines()
    if (sum(s.startswith('VERSION ') for s in lines)!=1 or sum(s=='//' for s in lines)!=1
        or any(lines[lines.index('//')+1:]) or '/gene="PIK3C2A"' not in text
        or '/db_xref="GeneID:5286"' not in text or '/db_xref="taxon:9606"' not in text):raise ValueError('One complete human PIK3C2A record required')
    if (len(re.findall(r'^     CDS\s+',text,re.M))!=1 or set(re.findall(r'/gene="([^"]+)"',text))!={'PIK3C2A'}
        or set(re.findall(r'/db_xref="GeneID:(\d+)"',text))!={'5286'} or set(re.findall(r'/db_xref="taxon:(\d+)"',text))!={'9606'}):raise ValueError('Single CDS and consistent gene/taxon qualifiers required')
    x=parse_genbank(text)
    if x['accession']!='NM_002645.4' or x['protein_id']!='NP_002636.2':raise ValueError('Exact version linkage required')
    if (re.findall(r'/codon_start=(\d+)',text)!=['1'] or re.findall(r'/transl_table=(\d+)',text) not in [[],['1']]
        or x['transl_except_annotations'] or re.search(r'/(?:exception|pseudo|pseudogene|ribosomal_slippage|trans_splicing)\b',text)):raise ValueError('Ordinary complete standard-code CDS required')
    dna=x['sequence'];start=x['CDS_start_nt_1based'];end=x['CDS_end_nt_1based'];coding=dna[start-1:end]
    if len(coding)<6 or coding[:3]!='ATG' or translate(coding[-3:])!='*':raise ValueError('Complete AUG/terminal-stop CDS required')
    encoded=translate(coding[:-3]);rc=rna['composition'];pc=protein['composition']
    if '*' in encoded or set(encoded)-set(AA) or encoded!=x['annotated_translation']:raise ValueError('Complete literal CDS must equal annotation')
    if (len(coding)!=3*pc['length']+3 or len(encoded)!=pc['length'] or shab(encoded.encode())!=pc['sha256_normalized']
        or {a:encoded.count(a) for a in AA}!=pc['standard_amino_acid_counts']):raise ValueError('Protein differs from retained MANE digest/vector')
    if (len(dna)!=rc['length'] or shab(dna.encode())!=rc['sha256_normalized']
        or shab(dna.replace('T','U').encode())!=rna['rna_U_comparison_sha256']
        or {a:dna.count(a) for a in 'ACGUT'}!=rc['canonical_base_counts']):raise ValueError('Whole RNA differs from retained MANE digest/vector')
    return {'RNA_accession':x['accession'],'RNA_length':len(dna),'DNA_sha256':shab(dna.encode()),
        'RNA_U_sha256':shab(dna.replace('T','U').encode()),'RNA_U_counts':{a:dna.replace('T','U').count(a) for a in 'ACGU'},
        'protein_accession':x['protein_id'],'protein_length':len(encoded),'protein_sha256':shab(encoded.encode()),
        'AA_counts':{a:encoded.count(a) for a in AA},'CDS_including_stop_1based':[start,end],'coding_body_1based':[start,end-3],
        'CDS_including_stop_nt':len(coding),'coding_nt':len(coding)-3,'coding_DNA_sha256':shab(coding[:-3].encode()),
        'start_RNA':coding[:3].replace('T','U'),'stop_RNA':coding[-3:].replace('T','U'),'complete_encoding_matches_annotation_and_MANE':True}


def reference():
    mane=json.loads((ROOT/'results/mane_sequence_audit.json').read_text())
    rows=[x for x in mane['selected_summary_rows'] if x['symbol']=='PIK3C2A']
    if len(rows)!=1 or rows[0]['RefSeq_nuc']!='NM_002645.4' or rows[0]['RefSeq_prot']!='NP_002636.2':raise ValueError('One exact retained MANE pair required')
    r,p=[next(x for x in mane['selected_fasta_records'][key] if x['accession']==acc) for key,acc in [('refseq_rna.fna.gz','NM_002645.4'),('refseq_protein.faa.gz','NP_002636.2')]]
    return r,p,rows[0]


def require_plan(plan,frozen=False):
    if (plan.get('schema')!='pik3c2a_encoding_plan_v1' or plan.get('status') not in ['DRAFT','FROZEN']
        or plan.get('source_contract')!=SOURCE_CONTRACT or plan.get('expected')!=EXPECTED or plan.get('limits')!=LIMITS
        or plan.get('phase_files')!=list(PHASE_FILES) or set(plan.get('input_sha256',{}))!=set(INPUTS)):raise ValueError('Exact encoding contract required')
    if frozen and (plan['status']!='FROZEN' or set(plan.get('approval_sha256',{}))!=set(APPROVALS)):raise ValueError('Frozen root/peer approved plan required')


def authenticate(plan):
    for n,h in {**plan['input_sha256'],**FIXED}.items():
        if Path(ROOT/n).is_symlink() or sha(ROOT/n)!=h or (n in FIXED and plan['input_sha256'].get(n)!=h):raise ValueError('Immutable input changed: '+n)


def resources(extra=0):
    if sha(ROOT/BUDGET)!=BUDGET_SHA:raise ValueError('Budget receipt changed')
    budget=json.loads((ROOT/BUDGET).read_text());paths=[PRIVATE,*PRIVATE.rglob('*')] if PRIVATE.exists() else []
    if PRIVATE.is_symlink() or any(p.is_symlink() or p.stat().st_uid!=1000 or p.stat().st_mode&0o777!=(0o700 if p.is_dir() else 0o600) for p in paths):raise ValueError('Owned700/600 private cache required')
    private=max(sum(p.stat().st_size for p in paths),sum(p.stat().st_blocks*512 for p in paths))
    own=sum((ROOT/n).stat().st_size for n in PHASE_FILES if (ROOT/n).is_file())+extra
    other=sum(v['remaining_bytes'] for k,v in budget['open_phases'].items() if k!='pik3c2a_reference_encoding_v1')
    future=budget['reserved_future_output_bytes']+other+max(0,36864-own)
    project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())+extra;free=shutil.disk_usage(ROOT).free-extra
    memory=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    if private>131072 or own>36864 or project+future>=1073741824 or free-future-31363072-8388608-max(0,131072-private)<=1073741824 or memory<6442450944 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>268435456:raise ValueError('Phase/cache/project/free/memory/RSS guard')
    return {'phase_bytes':own,'private_max_bytes':private,'project_bytes':project,'root_free_bytes':free,'MemAvailable_bytes':memory}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,request,response,status,message,headers,target):return None


def read_response(response,sink=None):
    body=b'';failure=None
    try:
        while len(body)<65537:
            block=response.read(min(4096,65537-len(body)))
            if not block:break
            body+=block
            if sink is not None:sink.write(block);sink.flush()
    except http.client.IncompleteRead as e:
        tail=e.partial[:65537-len(body)];body+=tail;failure='IncompleteRead'
        if sink is not None:sink.write(tail);sink.flush()
    except Exception as e:failure=type(e).__name__
    headers={n:response.headers.get(n) for n in ['Content-Type','Content-Length','Content-Encoding','Date','ETag','Last-Modified']}
    oversized=any(v is not None and len(v)>128 for v in headers.values())
    return body,{'status':response.status,'final_URL':response.geturl(),'header_value_oversized':oversized,
        'headers':{n:v[:128] if v is not None else None for n,v in headers.items()},
        'body_complete':len(body)<=65536 and failure is None,'read_error':failure}


def prepare(path):
    if path.exists():raise ValueError('Preserve existing protocol')
    plan={'schema':'pik3c2a_encoding_plan_v1','status':'DRAFT','source_contract':SOURCE_CONTRACT,'expected':EXPECTED,
        'limits':LIMITS,'input_sha256':{n:sha(ROOT/n) for n in INPUTS},'phase_files':list(PHASE_FILES),
        'scope':'Exact reference encoding only; no source-cell isoform assignment, processing costs or model/kinetic/experimental data.'}
    require_plan(plan);authenticate(plan);reference();resources()
    body=(json.dumps(plan,separators=(',',':'))+'\n').encode();resources(len(body));path.write_bytes(body)
    print(json.dumps({'draft_sha256':sha(path),'bytes':len(body),'HTTP_requests':0}))


def run(path,expected_sha):
    plan=json.loads(path.read_text());require_plan(plan,True)
    if sha(path)!=expected_sha:raise ValueError('Frozen protocol changed')
    authenticate(plan)
    for n,h in plan['approval_sha256'].items():
        if sha(ROOT/n)!=h or json.loads((ROOT/n).read_text()).get('passed') is not True:raise ValueError('Authenticated passed approval required')
    output=ROOT/'results/pik3c2a_encoding_v1.json'
    if PRIVATE.exists() or PRIVATE.is_symlink() or output.exists():raise ValueError('Fresh once-only evidence paths required')
    os.umask(0o077);os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_CORE,(0,0));resource.setrlimit(resource.RLIMIT_CPU,(60,60))
    before=resources(4096);PRIVATE.mkdir(mode=0o700);started=time.monotonic();body=b'';http={};failure=None;facts=None
    try:
        request=urllib.request.Request(URL,headers={'Accept-Encoding':'identity','User-Agent':'vhcell-reference-encoding/1.0'},method='GET')
        with (PRIVATE/'NM_002645.4.gb').open('xb') as sink:
            try:response=urllib.request.build_opener(NoRedirect()).open(request,timeout=20)
            except urllib.error.HTTPError as e:response=e
            with response:body,http=read_response(response,sink)
        if (http['status']!=200 or http['final_URL']!=URL or not http['body_complete']
            or http['header_value_oversized'] or http['headers']['Content-Encoding'] not in [None,'','identity']
            or http['headers']['Content-Length'] not in [None,str(len(body))]):raise ValueError('Complete exact identity HTTP200 required; no retry/redirect')
        r,p,mane=reference();facts=validate(body.decode('utf-8'),r,p)
        for n in ['RNA_accession','protein_accession','RNA_length','protein_length','DNA_sha256','RNA_U_sha256','protein_sha256','CDS_including_stop_nt','coding_nt']:
            if facts[n]!=EXPECTED[n]:raise ValueError('Expected reference boundary changed: '+n)
        facts['MANE_pair']={n:mane[n] for n in ['RefSeq_nuc','RefSeq_prot','Ensembl_nuc','Ensembl_prot','MANE_status']}
    except Exception as e:failure={'type':type(e).__name__,'message':str(e)}
    try:
        authenticate(plan)
        if sha(path)!=expected_sha or time.monotonic()-started>90:raise ValueError('Protocol changed or wall budget exceeded')
        for n,h in plan['approval_sha256'].items():
            if sha(ROOT/n)!=h:raise ValueError('Approval changed')
        after=resources()
    except Exception as e:after={'guard_error':str(e)};failure=failure or {'type':type(e).__name__,'message':str(e)}
    report={'schema':'pik3c2a_reference_encoding_v1','passed':failure is None,'failure':failure,'protocol_sha256':expected_sha,
        'created_UTC':datetime.now(timezone.utc).isoformat(),'HTTP':http,'source_URL':URL,'HTTP_body_bytes':len(body),
        'raw_body_sha256':shab(body),'private_path':str(PRIVATE/'NM_002645.4.gb'),'facts':facts,'resources_before':before,'resources_after':after,
        'approval_sha256':plan['approval_sha256'],'publisher_checksum_available':False,
        'hash_basis':'Fresh official HTTPS body, exact mature-RNA and protein digest/vector corroboration against retained MANE; no latest fallback.',
        'source_cell_isoform_assigned':False,'model_or_rate_calls':0,'redirects_followed':0,'automatic_retries':0}
    encoded=(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n').encode()
    if len(encoded)>4096 or sum((ROOT/n).stat().st_size for n in PHASE_FILES if (ROOT/n).is_file())+len(encoded)>36864:raise ValueError('Compact phase report cap; private raw preserved')
    with output.open('xb') as f:f.write(encoded)
    print(json.dumps({'passed':report['passed'],'receipt_sha256':sha(output),'receipt_bytes':len(encoded)}))
    return int(not report['passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare');parser.add_argument('--run');parser.add_argument('--sha256');args=parser.parse_args()
    if args.prepare:prepare(ROOT/args.prepare)
    elif args.run and args.sha256:raise SystemExit(run(ROOT/args.run,args.sha256))
    else:parser.error('Use --prepare or exact reviewed --run/--sha256')
