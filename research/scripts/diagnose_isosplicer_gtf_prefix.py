"""Find one first parser error in a bounded, UNAUTHENTICATED source prefix.

The frozen parser is imported unchanged. Only one complete offending row may
be retained, never the prefix or a gene fixture. No normalization is attempted.
"""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time
import urllib.request
import zlib

from vhcell.isosplicer_gtf import parse_record

ROOT=Path(__file__).resolve().parents[1]
URL='https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/405/GCF_000001405.38_GRCh38.p12/GCF_000001405.38_GRCh38.p12_genomic.gtf.gz'
ARCHIVE_BYTES=40194142
MAX_COMPRESSED=4*1024**2
MAX_INFLATED=128*1024**2
BLOCK=65536
OLD_ERROR='Malformed or unsupported GTF attributes'
PINS={
 'src/vhcell/isosplicer_gtf.py':'190391e0a8a4f1c2d450f59c3028a63896c7c5f69fc74e4e3c6b3b40194b1074',
 'tests/test_isosplicer_gtf.py':'220e394639bf420b9bb79007cc74a14c750a40a700d13b2f2720bce135018c9d',
 'models/isosplicer_gtf_stream_protocol_v2.json':'95655b280a402df3a86072e89a606e1d17f00b6f9b012179b29484f1140dbf65',
 'runs/isosplicer_gtf_stream_v2/failure.json':'a2158b978fc9f5a7e8a0944a37c6bbc476758fd4a7a0aa02b16e79879372ecc3',
 'results/isosplicer_gtf_saved_failure_independent_review_v2.json':'75f3934b0756531f0b780055d993710768f18ae6f9f08cdcce24930439b5a897',
 'results/resource_budget_phase_v4.json':'ae60cddd74f01eff9e15a57dfd382d2a8f022bece7686d2fcb6264020f2c1e73',
}


def sha(content):return hashlib.sha256(content).hexdigest()


def diagnose(chunks,*,maximum_compressed=MAX_COMPRESSED,maximum_inflated=MAX_INFLATED):
    if any(isinstance(n,bool) or not isinstance(n,int) or not 0<n<=cap for n,cap in
           [(maximum_compressed,MAX_COMPRESSED),(maximum_inflated,MAX_INFLATED)]):
        raise ValueError('Explicit bounded diagnostic sizes required')
    compressed_hash,inflated_hash,examined_hash=hashlib.sha256(),hashlib.sha256(),hashlib.sha256()
    received=produced=examined=line_number=0
    buffer=b'';inflater=zlib.decompressobj(31)
    def finish(status,error=None,row=None,start=None):
        return ({'status':status,'scope':'UNAUTHENTICATED INPUT DIAGNOSTIC ONLY',
          'whole_publisher_MD5_authenticated':False,'accepted_Release109_or_gene_fixture':False,
          'compressed_bytes_received':received,'inflated_bytes_produced':produced,
          'uncompressed_bytes_examined':examined,'compressed_prefix_sha256':compressed_hash.hexdigest(),
          'inflated_prefix_sha256':inflated_hash.hexdigest(),'examined_prefix_sha256':examined_hash.hexdigest(),
          'prefix_hash_scopes':'Received compressed and produced inflated blocks can extend beyond the error row; examined prefix ends at that row.',
          'error':str(error) if error is not None else None,'error_type':type(error).__name__ if error is not None else None,
          'same_error_as_frozen_v2':str(error)==OLD_ERROR if error is not None else False,
          'row_line_number':line_number if row is not None else None,
          'row_start_uncompressed_byte':start,'row_end_uncompressed_byte':examined if row is not None else None,
          'row_bytes':len(row) if row is not None else 0,'row_sha256':sha(row) if row is not None else None},row)
    iterator=iter(chunks)
    while received<maximum_compressed and produced<maximum_inflated:
        try:chunk=next(iterator)
        except StopIteration:return finish('BLOCKED_NO_ERROR_PREFIX_EOF')
        if not isinstance(chunk,bytes) or len(chunk)>min(BLOCK,maximum_compressed-received):
            raise ValueError('Diagnostic compressed chunk exceeds remaining budget')
        if not chunk:continue
        received+=len(chunk);compressed_hash.update(chunk);pending=chunk
        while pending and produced<maximum_inflated:
            try:content=inflater.decompress(pending,min(BLOCK,maximum_inflated-produced))
            except zlib.error as error:return finish('BLOCKED_INVALID_GZIP',error)
            pending=inflater.unconsumed_tail
            produced+=len(content);inflated_hash.update(content)
            pieces=content.split(b'\n')
            for index,piece in enumerate(pieces):
                complete=index<len(pieces)-1
                if len(buffer)+len(piece)+(1 if complete else 0)>BLOCK:
                    return finish('BLOCKED_LINE_BOUND')
                buffer+=piece
                if not complete:continue
                raw=buffer+b'\n';buffer=b'';start=examined
                examined+=len(raw);examined_hash.update(raw);line_number+=1
                try:
                    text=raw.decode('utf-8')
                    if text.strip() and not text.startswith('#'):parse_record(text)
                except (ValueError,UnicodeDecodeError) as error:
                    return finish('PARSER_ERROR_FOUND',error,raw,start)
            if inflater.unused_data:return finish('BLOCKED_TRAILING_GZIP_DATA')
    if produced>=maximum_inflated:return finish('BLOCKED_NO_ERROR_WITHIN_INFLATED_BOUND')
    return finish('BLOCKED_NO_ERROR_WITHIN_COMPRESSED_BOUND')


def fetch_prefix(metadata,*,maximum_compressed=MAX_COMPRESSED,opener=urllib.request.urlopen):
    if isinstance(maximum_compressed,bool) or not isinstance(maximum_compressed,int) or not 0<maximum_compressed<=MAX_COMPRESSED:
        raise ValueError('Bounded prefix request required')
    request=urllib.request.Request(URL,headers={'Range':f'bytes=0-{maximum_compressed-1}','Accept-Encoding':'identity'})
    with opener(request,timeout=20) as response:
        headers=dict(response.headers)
        if len(json.dumps(headers).encode())>8192:raise ValueError('HTTP header metadata bound exceeded')
        if response.headers.get('Content-Encoding','identity')!='identity':raise ValueError('Identity HTTP encoding required')
        if response.status==206:
            if response.headers.get('Content-Range')!=f'bytes 0-{maximum_compressed-1}/{ARCHIVE_BYTES}':
                raise ValueError('Exact diagnostic Content-Range required before reading a body')
            length=response.headers.get('Content-Length')
            if length is not None and length!=str(maximum_compressed):raise ValueError('Range length mismatch')
        elif response.status==200:
            if response.headers.get('Content-Length')!=str(ARCHIVE_BYTES) or response.headers.get('Content-Range') is not None:
                raise ValueError('Ignored Range requires exact full length and unambiguous origin')
        else:raise ValueError('Only exact206 or bounded full-length200 is permitted')
        metadata.update({'url':URL,'status':response.status,'headers':headers,'body_bytes_read':0,
                         'range_requested':f'bytes=0-{maximum_compressed-1}'})
        while metadata['body_bytes_read']<maximum_compressed:
            content=response.read(min(BLOCK,maximum_compressed-metadata['body_bytes_read']))
            if not content:break
            metadata['body_bytes_read']+=len(content)
            if metadata['body_bytes_read']>maximum_compressed:raise ValueError('Prefix transfer bound exceeded')
            yield content


def authenticate(pins):
    for name,expected in pins.items():
        path=ROOT/name
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT) or sha(path.read_bytes())!=expected:
            raise ValueError('Diagnostic input changed: '+name)


def budget():
    phase=json.loads((ROOT/'results/resource_budget_phase_v4.json').read_text())
    visible=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
    if visible+phase['reserved_future_output_bytes']>=1024**3 or free-98304<=1024**3:
        raise ValueError('Diagnostic project/free-space guard failed')
    return {'project_path_visible_bytes':visible,'filesystem_free_bytes':free}


def prepare(output):
    pins={**PINS,**{name:sha((ROOT/name).read_bytes()) for name in
           ['scripts/diagnose_isosplicer_gtf_prefix.py','tests/test_isosplicer_gtf_diagnostic.py','scripts/run_python.py','src/vhcell/__init__.py']}}
    authenticate(pins)
    record={'schema_version':1,'registered_utc':datetime.now(timezone.utc).isoformat(),'input_sha256':pins,
      'authorization_basis':'Explicit root instruction: one bounded input diagnostic without another checkpoint; old reviews are provenance, not approval of a reconstruction retry.',
      'url':URL,'maximum_compressed_bytes':MAX_COMPRESSED,'maximum_inflated_bytes':MAX_INFLATED,
      'block_and_line_bytes':BLOCK,'maximum_durable_job_bytes':98304,'maximum_row_bytes':BLOCK,
      'wall_seconds':60,'RAM_bytes':256*1024**2,'CPU_affinity_count':1,
      'source_is_not_whole_file_authenticated':True,'no_gene_fixture_workbook_model_or_fix':True,
      'preparation_resources':budget()}
    target=ROOT/output
    if not target.resolve().is_relative_to(ROOT):raise ValueError('Project-local registration required')
    with target.open('x') as stream:json.dump(record,stream,indent=2);stream.write('\n')
    return {'protocol':output,'sha256':sha(target.read_bytes()),'body_read':False}


def run(protocol,protocol_sha,output):
    authenticate({protocol:protocol_sha});plan=json.loads((ROOT/protocol).read_text());authenticate(plan['input_sha256'])
    if (plan['url']!=URL or plan['maximum_compressed_bytes']!=MAX_COMPRESSED or plan['maximum_inflated_bytes']!=MAX_INFLATED
            or plan['maximum_durable_job_bytes']!=98304 or plan['block_and_line_bytes']!=BLOCK):
        raise ValueError('Exact authorized diagnostic limits required')
    destination=ROOT/output
    if destination.exists() or not destination.resolve().is_relative_to(ROOT):raise ValueError('Fresh project-local diagnostic path required')
    before=budget();os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS,(256*1024**2,256*1024**2))
    resource.setrlimit(resource.RLIMIT_CPU,(55,60));started=time.monotonic();http={}
    with closing(fetch_prefix(http)) as chunks:record,row=diagnose(chunks)
    authenticate(plan['input_sha256']);authenticate({protocol:protocol_sha})
    record.update({'protocol':protocol,'protocol_sha256':protocol_sha,'input_sha256':plan['input_sha256'],
      'HTTP':http,'elapsed_seconds':time.monotonic()-started,'resources_before':before,'resources_after':budget(),
      'row_scope':'UNAUTHENTICATED unselected annotation row for input diagnostics only','model_or_SSA_calls':0})
    encoded=(json.dumps(record,indent=2,allow_nan=False)+'\n').encode()
    if len(encoded)>16384 or (row is not None and len(row)>BLOCK):raise ValueError('Diagnostic evidence bound exceeded')
    destination.mkdir()
    if row is not None:
        with (destination/'offending_row.txt').open('xb') as stream:stream.write(row)
    with (destination/'diagnostic.json').open('xb') as stream:stream.write(encoded)
    budget()
    return {'status':record['status'],'diagnostic_sha256':sha(encoded),'row_sha256':record['row_sha256'],
            'whole_publisher_MD5_authenticated':False,'same_error_as_frozen_v2':record['same_error_as_frozen_v2']}


def main():
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    p=commands.add_parser('prepare');p.add_argument('--output',required=True)
    r=commands.add_parser('run')
    for name in ['protocol','protocol-sha','output']:r.add_argument('--'+name,required=True)
    args=parser.parse_args()
    result=prepare(args.output) if args.command=='prepare' else run(args.protocol,args.protocol_sha,args.output)
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__':main()
