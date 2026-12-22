"""Recover matched RNA and guide-count groups from Yale's public neural perturbation study."""
import argparse
from collections import Counter
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import time
from urllib.request import Request,urlopen
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.io import mmread
from threadpoolctl import threadpool_limits
from neural_choose_counts import group_profiles


def guide_target(guide):
    match=re.fullmatch(r'(.+)_GRNA[0-9]+',guide)
    if not match:
        raise ValueError(f'Unrecognized guide identifier {guide}')
    name=match.group(1)
    return {'negCONTROL':'NT','SUV420H1':'KMT5B'}.get(name,name)


def call_guides(matrix,barcodes,guides,rna_cells):
    matrix=matrix.tocsr()
    matrix.sum_duplicates()
    if matrix.shape!=(len(barcodes),len(guides)) or not np.isfinite(matrix.data).all() or np.any(matrix.data<0):
        raise ValueError('Invalid guide matrix')
    axis={b:i for i,b in enumerate(barcodes)}
    if len(axis)!=len(barcodes) or len(set(rna_cells))!=len(rna_cells):
        raise ValueError('Ambiguous barcode within sample')
    labels=[guide_target(g) for g in guides]
    found={}
    for col,name in enumerate(rna_cells):
        match=re.fullmatch(r'(.+)-[0-9]+',name)
        if not match:
            raise ValueError(f'Invalid RNA barcode {name}')
        row=axis.get(match.group(1))
        if row is None:
            continue
        lo,hi=matrix.indptr[row:row+2]
        counts=matrix.data[lo:hi]
        if len(counts):
            best=counts.argmax()
            if counts[best]>=5 and counts[best]>=.8*counts.sum() and (counts==counts[best]).sum()==1:
                found[col]=labels[matrix.indices[lo+best]]
    return found


def panel(bank_genes,readouts,guide_axis):
    excluded={guide_target(g) for g in guide_axis} | {g.rsplit('_',1)[0] for g in guide_axis}
    counts=Counter(readouts)
    indices={g:i for i,g in enumerate(readouts)}
    genes=[g for g in bank_genes if counts[g]==1 and g not in excluded]
    return genes,np.array([indices[g] for g in genes])


def release(manifest):
    records={}
    with gzip.open(manifest,'rt') as stream:
        samples=stream.read().split('^SAMPLE = ')[1:]
    for sample in samples:
        title=re.search(r'^!Sample_title = (.+)$',sample,re.M).group(1).strip()
        stage,molecule,rep=re.fullmatch(r'(.+)_(mRNA|gRNA)_R([1-4])',title).groups()
        entries=re.findall(r'^!Sample_supplementary_file_\d+ = (\S+)',sample,re.M)
        if len(entries)!=3:
            raise ValueError(f'Expected three deposited files for {title}')
        records[stage,molecule,int(rep)]=[entry.replace('ftp:','https:',1) for entry in entries]
    return records


def payload(url):
    """Fetch byte ranges into a bounded buffer and authenticate each HTTP range."""
    for attempt in range(5):
        try:
            with urlopen(Request(url,method='HEAD'),timeout=50) as response:
                size=int(response.headers['Content-Length'])
            break
        except OSError:
            if attempt==4:raise
            time.sleep(2**attempt)
    content=bytearray(size)
    step=8<<20
    def receive(start):
        end=min(start+step,size)-1
        for attempt in range(6):
            try:
                req=Request(url,headers={'Range':f'bytes={start}-{end}'})
                with urlopen(req,timeout=90) as response:
                    if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{size}':
                        raise ValueError('Server did not return the requested interval')
                    block=response.read()
                if len(block)!=end-start+1:
                    raise IOError('Incomplete source bytes')
                content[start:end+1]=block
                return
            except OSError:
                if attempt==5:raise
                time.sleep(2**attempt)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(receive,range(0,size,step)))
    return content


def get(url,metadata):
    content=payload(url)
    metadata[url.split('/')[-1]]=dict(bytes=len(content),sha256=hashlib.sha256(content).hexdigest())
    if '.mtx.gz' not in url:
        return gzip.decompress(content).decode().splitlines()
    with gzip.GzipFile(fileobj=BytesIO(content)) as gz,threadpool_limits(limits=2):
        matrix=mmread(gz)
        if gz.read().strip():
            raise ValueError('Unexpected trailing Matrix Market records')
    return matrix


def prepare(manifest,bank,stage,lane,output):
    records=release(manifest)
    sources={}
    rna_bc,rna_features,rna_matrix=records[stage,'mRNA',lane]
    gd_bc,gd_guides,gd_matrix=records[stage,'gRNA',lane]
    cells=get(rna_bc,sources);features=[r.split('\t') for r in get(rna_features,sources)]
    if {r[2] for r in features}!={'Gene Expression'}:
        raise ValueError('Non-RNA features found in deposited matrix')
    guide_names=get(gd_guides,sources)
    received=get(gd_matrix,sources)
    assignment=call_guides(received,get(gd_bc,sources),guide_names,cells)
    with np.load(bank) as frozen:
        genes,gi=panel(frozen['genes'].tolist(),[r[1] for r in features],guide_names)
    complete_targets=sorted(set(map(guide_target,guide_names))-{'NT'})
    targets=sorted(set(assignment.values()))
    columns=np.asarray(sorted(assignment),dtype=int)
    groups=np.asarray([targets.index(assignment[i]) for i in columns],dtype=int)
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,genes=np.array(genes),gene_indices=gi,targets=np.array(targets),
                        all_targets=np.array(complete_targets),groups=groups,columns=columns,lane=lane,
                        original_shape=np.array([len(features),len(cells)]),matrix_url=np.array(rna_matrix))
    qc=dict(stage=stage,lane=lane,source_files=sources,raw_features=len(features),RNA_cells=len(cells),
            cells_called=len(columns),guide_source_rows=received.shape[0],all_guide_features=guide_names,counts=dict(zip(targets,np.bincount(groups).tolist())))
    output.with_suffix('.json').write_text(json.dumps(qc,indent=2)+'\n')
    print(stage,lane,'guide calls',len(columns),'targets',len(targets),flush=True)


def recover(input_file,output):
    sources={}
    with np.load(input_file) as plan:
        raw=get(str(plan['matrix_url']),sources).tocsc()
        if raw.shape!=tuple(plan['original_shape']):
            raise ValueError('RNA axis lengths differ from published matrix')
        means,counts=group_profiles(raw,plan['gene_indices'],plan['columns'],plan['groups'],53912.,chunk_size=512)
        temp=output.with_suffix('.tmp.npz')
        np.savez_compressed(temp,genes=plan['genes'],targets=plan['targets'],all_targets=plan['all_targets'],
                            means=means,counts=counts,lane=plan['lane'])
    temp.replace(output)
    qc=dict(sources=sources,observation_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    output.with_suffix('.json').write_text(json.dumps(qc,indent=2)+'\n')
    print('Saved grouped RNA',output,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='operation',required=True)
    prep=commands.add_parser('prepare')
    prep.add_argument('manifest',type=Path);prep.add_argument('bank',type=Path)
    prep.add_argument('stage');prep.add_argument('lane',type=int);prep.add_argument('output',type=Path)
    observe=commands.add_parser('observe')
    observe.add_argument('input_file',type=Path);observe.add_argument('output',type=Path)
    args=vars(parser.parse_args()); operation=args.pop('operation')
    {'prepare':prepare,'observe':recover}[operation](**args)
