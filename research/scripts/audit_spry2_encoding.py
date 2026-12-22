"""Exact bounded SPRY2 RefSeq RNA/CDS/protein gate; no cell isoform inference."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import urllib.error
import urllib.request

from audit_pten_compatibility import parse_genbank, translate

ROOT=Path(__file__).resolve().parents[1]
CACHE=Path('/home/ubuntu/.cache/vhcell-mtor-source-v1')
PRIVATE=CACHE/'spry2_encoding_v1'
OUT=ROOT/'results/spry2_reference_encoding_v1.json'
AA='ACDEFGHIKLMNPQRSTVWY'
PINS={'results/resource_budget_phase_v8.json':'d50bbae36e5aef32d9c79e92b866e0109a2638148eca788bb80c19ceb6da3499',
 'results/mane_sequence_audit.json':'d26e5eaeca07b06143e9094cb577bf9e8dea7bb25f13c27f4ec2085ff26b49f9',
 'scripts/audit_pten_compatibility.py':'d110f24bc4cd7164109b0be1fa4d82adb9448022ee809db2bba51c0067e82f60'}
SOURCES=[('NM_005842.4.gb','nuccore','NM_005842.4','gb',49152),
         ('NP_005833.1.fasta','protein','NP_005833.1','fasta',4096)]


def sha(body):return hashlib.sha256(body).hexdigest()


def validate(genbank,fasta,rna_record,protein_record):
    """Require one ordinary complete table1 CDS, exact reference versions/vector."""
    lines=genbank.splitlines()
    if (sum(x.startswith('VERSION ') for x in lines)!=1 or sum(x=='//' for x in lines)!=1
            or any(lines[lines.index('//')+1:]) or '/gene="SPRY2"' not in genbank
            or '/db_xref="taxon:9606"' not in genbank or '/db_xref="GeneID:10253"' not in genbank):
        raise ValueError('One complete human SPRY2 transcript record required')
    parsed=parse_genbank(genbank)
    if parsed['accession']!='NM_005842.4' or parsed['protein_id']!='NP_005833.1':
        raise ValueError('Exact versioned transcript/protein linkage required')
    # This gate supports ordinary complete table1 coding only. No exceptions or
    # alternate initiation are silently reinterpreted from another transcript.
    if (re.findall(r'/codon_start=(\d+)',genbank)!=['1'] or re.findall(r'/transl_table=(\d+)',genbank) not in [[],['1']]
            or parsed['transl_except_annotations'] or re.search(r'/(?:exception|pseudo|ribosomal_slippage|trans_splicing)\b',genbank)):
        raise ValueError('Ordinary complete standard-code CDS required')
    flines=fasta.splitlines()
    if (not flines or flines[0].split()[0]!='>NP_005833.1' or sum(x.startswith('>') for x in flines)!=1
            or '[Homo sapiens]' not in flines[0]):raise ValueError('One exact human protein FASTA required')
    protein=''.join(flines[1:])
    if not protein or set(protein)-set(AA):raise ValueError('Unambiguous standard protein required')
    sequence=parsed['sequence'];start,end=parsed['CDS_start_nt_1based'],parsed['CDS_end_nt_1based']
    coding=sequence[start-1:end]
    if len(coding)<6 or coding[:3]!='ATG' or translate(coding[-3:])!='*':
        raise ValueError('Complete AUG CDS and standard terminal stop required')
    encoded=translate(coding[:-3])
    if '*' in encoded or encoded!=protein or encoded!=parsed['annotated_translation']:
        raise ValueError('CDS/GenBank annotation/separate protein must match completely')
    rna=rna_record['composition'];prot=protein_record['composition'];base_counts=Counter(sequence);aa_counts={k:protein.count(k) for k in AA}
    if (len(sequence)!=rna['length'] or sha(sequence.encode())!=rna['sha256_normalized']
            or sha(sequence.replace('T','U').encode())!=rna_record['rna_U_comparison_sha256']
            or {k:base_counts[k] for k in 'ACGUT'}!=rna['canonical_base_counts']
            or len(protein)!=prot['length'] or sha(protein.encode())!=prot['sha256_normalized']
            or aa_counts!=prot['standard_amino_acid_counts']):
        raise ValueError('Reference digest/length/composition differs from retained MANE')
    return {'RNA':{'accession':'NM_005842.4','length':len(sequence),'RNA_U_sha256':sha(sequence.replace('T','U').encode()),
                  'base_counts':{k:sequence.replace('T','U').count(k) for k in 'ACGU'}},
        'protein':{'accession':'NP_005833.1','length':len(protein),'sha256':sha(protein.encode()),'AA_counts':aa_counts},
        'encoding':{'CDS_including_stop_1based':[start,end],'coding_body_1based':[start,end-3],
            'start_RNA':coding[:3].replace('T','U'),'stop_RNA':coding[-3:].replace('T','U'),
            'table1_CDS_equals_annotation_and_separate_protein':True,'RNA_and_protein_equal_MANE':True,
            'CDS_length_includes_3nt_stop':len(coding),'transl_except_annotations':[]}}


def read_allowance(used,limit):
    # The sentinel is charged even on failure; network + private body <=128KiB.
    if type(used)!=int or type(limit)!=int or min(used,limit)<0 or limit==0 or used+limit+1>65536:
        raise ValueError('Whole-phase bounded read including sentinel required')
    return limit+1


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,request,response,status,message,headers,target):return None


def authenticate():
    for name,value in PINS.items():
        if sha((ROOT/name).read_bytes())!=value:raise ValueError('Changed input '+name)


def resources():
    paths=[CACHE]+list(CACHE.rglob('*'))
    if any(p.is_symlink() or p.stat().st_uid!=os.getuid() for p in paths):raise ValueError('Owned nonsymlink cache required')
    logical=sum(p.stat().st_size for p in paths if p.is_file());allocated=sum(p.stat().st_blocks*512 for p in paths)
    project=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
    memory=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    if (max(logical,allocated)+131072>2097152 or project+2097152+32768>=1073741824
            or free-2097152-131072<=1073741824 or memory<6442450944):raise ValueError('v8 storage/memory floor')
    return dict(cache_logical=logical,cache_allocated=allocated,project=project,root_free=free,MemAvailable=memory)


def acquire(name,db,accession,kind,limit,used,rows):
    url='https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db='+db+'&id='+accession+'&rettype='+kind+'&retmode=text'
    row={'name':name,'url':url,'retrieval_UTC':datetime.now(timezone.utc).isoformat(),'bytes':0,'accepted':False}
    rows.append(row);body=b'';error=None;cap=read_allowance(used,limit)
    request=urllib.request.Request(url,headers={'Accept-Encoding':'identity','User-Agent':'vhcell-source-reference/1.0'})
    try:
        try:response=urllib.request.build_opener(NoRedirect()).open(request,timeout=20)
        except urllib.error.HTTPError as failure:response=failure
        with response:
            row['status']=response.status;row['headers']={k:response.headers.get(k) for k in ['Content-Type','Content-Length','Date']}
            if response.status in [301,302,303,307,308]:raise ValueError('Redirect not authorized')
            if response.headers.get('Content-Encoding','identity') not in ['identity','']:raise ValueError('Encoded response unsupported')
            try:
                while len(body)<cap:
                    block=response.read(min(4096,cap-len(body)))
                    if not block:break
                    body+=block
            except http.client.IncompleteRead as partial:
                body+=partial.partial[:cap-len(body)];raise ValueError('Truncated response')
            if response.status!=200:raise ValueError('HTTP status '+str(response.status))
            if len(body)>limit:raise ValueError('Per-record body cap reached')
            declared=response.headers.get('Content-Length')
            if declared and int(declared)!=len(body):raise ValueError('Incomplete declared response')
            row['accepted']=True
    except Exception as failure:error=failure;row['error']=type(failure).__name__+': '+str(failure)
    row.update(bytes=len(body),sha256=sha(body),private_path=str(PRIVATE/name))
    with (PRIVATE/name).open('xb') as stream:stream.write(body)
    if error:raise error
    return body.decode('ascii')


def main():
    authenticate()
    if OUT.exists() or PRIVATE.exists() or PRIVATE.is_symlink():raise ValueError('Fresh once-only evidence paths required')
    os.umask(0o077);os.sched_setaffinity(0,{0});before=resources();PRIVATE.mkdir(mode=0o700)
    rows=[];failure=None;facts=None
    try:
        rna=acquire(*SOURCES[0],0,rows)
        resources();protein=acquire(*SOURCES[1],sum(r['bytes'] for r in rows),rows)
        mane=json.loads((ROOT/'results/mane_sequence_audit.json').read_text())
        selected=[r for r in mane['selected_summary_rows'] if r['symbol']=='SPRY2']
        if (len(selected)!=1 or selected[0]['RefSeq_nuc']!='NM_005842.4' or selected[0]['RefSeq_prot']!='NP_005833.1'):
            raise ValueError('One exact retained SPRY2 MANE pair required')
        reference=selected[0]
        records=[]
        for key,acc in [('refseq_rna.fna.gz','NM_005842.4'),('refseq_protein.faa.gz','NP_005833.1')]:
            selected_records=[r for r in mane['selected_fasta_records'][key] if r['accession']==acc]
            if len(selected_records)!=1:raise ValueError('Unique versioned reference record required')
            records.append(selected_records[0])
        facts=validate(rna,protein,*records)
        if facts['RNA']['length']!=2286 or facts['protein']['length']!=315:raise ValueError('Expected full reference lengths required')
        facts['MANE_pair']={k:reference[k] for k in ['RefSeq_nuc','RefSeq_prot','Ensembl_nuc','Ensembl_prot','MANE_status']}
    except Exception as error:failure={'type':type(error).__name__,'message':str(error)}
    try:
        authenticate();after=resources()
        body_bytes=sum(r['bytes'] for r in rows);private_bytes=sum(p.stat().st_size for p in PRIVATE.rglob('*') if p.is_file())
        if body_bytes+private_bytes>131072:raise ValueError('Combined HTTP/private primary cap')
    except Exception as error:
        after={'guard_error':str(error)};failure=failure or {'type':type(error).__name__,'message':str(error)}
    receipt={'schema':'spry2_reference_encoding_v1','passed':failure is None,'failure':failure,'facts':facts,
        'source_receipts':rows,'input_sha256':PINS,'producer_sha256':sha(Path(__file__).read_bytes()),
        'test_sha256':sha((ROOT/'tests/test_spry2_encoding.py').read_bytes()),'resources_before':before,'resources_after':after,
        'HTTP_body_bytes':sum(r['bytes'] for r in rows),'combined_HTTP_and_private_primary_bytes':2*sum(r['bytes'] for r in rows),
        'publisher_checksum_available':False,'hash_basis':'Fresh official HTTPS record, independently matched to retained MANE sequence digests and composition vectors',
        'automatic_retries':0,'source_cell_isoform_resolved':False,'model_rate_solver_calls':0,
        'cost_scope':'Full reference ORF incorporation includes first Met; mature RNA body only, no cap/polyA/splicing/folding/processing/recycling credit.'}
    encoded=(json.dumps(receipt,separators=(',',':'))+'\n').encode()
    if len(encoded)>8192:raise ValueError('Compact encoding receipt cap')
    with OUT.open('xb') as stream:stream.write(encoded)
    print(json.dumps({'passed':receipt['passed'],'failure':failure,'HTTP_bytes':receipt['HTTP_body_bytes'],'receipt_sha256':sha(encoded)}))
    return int(failure is not None)


if __name__=='__main__':raise SystemExit(main())
