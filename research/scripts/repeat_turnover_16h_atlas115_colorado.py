"""Measure registered Colorado survey/peptide pairs on one bounded Linux core with no remote storage."""
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request, urlopen

import numpy as np
from repeat_p21_probability109_issue import checked
from repeat_p21_probability_review import remote
from repeat_turnover_16h_atlas115_measure import measure_file
from repeat_turnover_16h_atlas115_receivers import pool_backbones, verify_issue
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_npz,save_json


class CheckedStream:
    """Bind the physical response to the previously archived, opaque source file."""
    def __init__(self,stream,expected):
        self.stream=stream
        self.expected=expected
        self.checksum=sha256()
        self.length=0

    def read(self,size=-1):
        block=self.stream.read(size)
        self.checksum.update(block)
        self.length+=len(block)
        return block

    def finish(self):
        while self.read(262144):pass
        if self.checksum.hexdigest()!=self.expected['sha256'] or self.length!=self.expected['bytes']:
            raise ValueError('Remote physical byte stream differs from the external archive')


def measure_registered(case):
    with ExitStack() as stack:
        streams=[]
        for item in (case['psm'],case['survey']):
            response=stack.enter_context(urlopen(Request(item['url'],headers={'If-Match':item['etag'],'Accept-Encoding':'identity'}),timeout=60))
            if response.status!=200 or response.headers['ETag']!=item['etag'] or int(response.headers['Content-Length'])!=item['bytes']:
                raise ValueError('Inconsistent native ETag, size or status')
            streams.append(CheckedStream(response,item))
        values=measure_file(*streams,case['accessions'],set(case['accessions'].values()),case['survey']['kind']=='mzML.gz')
        for s in streams:s.finish()
    return values


def physical_pairs(registry):
    pairs=defaultdict(dict)
    for entry in registry:
        kind='psm' if entry['kind']=='pep.xml' else 'survey'
        key=entry['culture'],entry['fraction']
        if kind in pairs[key]:raise ValueError('Duplicated physical fraction')
        pairs[key][kind]=entry
    cultures=sorted({c for c,_ in pairs})
    # The deposited instruments number their 20 physical fractions 1, 13–30
    # and 32. The registered archive supplies those native identifiers.
    fractions=[{f for d,f in pairs if d==c} for c in cultures]
    if len(cultures)!=3 or len(fractions[0])!=20 or any(fs!=fractions[0] for fs in fractions):
        raise ValueError('Different biological preparations or fraction coverage')
    if any(set(v)!={'psm','survey'} for v in pairs.values()):raise ValueError('Missing physical partner')
    return cultures,pairs


def run(studies,backup):
    root,proof=verify_issue(studies,backup)
    registry=json.loads((root/'colorado_receiving_registry.json').read_text())['files']
    ident=json.loads((root/'gene_identifiers.json').read_text())
    cultures,pairs=physical_pairs(registry)
    # Import the exact standalone measurement functions on the host. Its disk is
    # full, so both author streams are hashed during physical measurement.
    import inspect
    import repeat_turnover_16h_atlas115_measure as primitives
    implementation=inspect.getsource(primitives)+'\nfrom contextlib import ExitStack\nfrom hashlib import sha256\nfrom urllib.request import Request,urlopen\nimport sys,io\n'
    implementation+='\n'.join(inspect.getsource(item) for item in (CheckedStream,measure_registered))
    implementation+="\nz=measure_registered(json.load(sys.stdin));b=io.BytesIO();np.savez_compressed(b,**z);sys.stdout.buffer.write(b.getvalue())\n"
    adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    point_files=defaultdict(list);manifests={}
    for c,f in sorted(pairs,key=lambda k:(k[1],k[0])):
        pair=pairs[c,f];inputs={}
        for name in ('psm','survey'):
            item=pair[name];src=root/'physical'/c/item['name'];side=src.with_name(src.name+'.sha256')
            while not side.is_file():time.sleep(20)
            h=side.read_text().strip();checked(src,h);inputs[name]=dict(item,sha256=h)
        dest=root/'outcomes/colorado_fractions'/c/(str(f)+'.npz');receipt=dest.with_suffix('.json')
        case=dict(**inputs,accessions=ident['accessions']);sign={k:v['sha256'] for k,v in inputs.items()}
        if not receipt.is_file():
            for retry in range(5):
                try:
                    output=remote(adapter,implementation,'measure',json.dumps(case).encode());break
                except subprocess.CalledProcessError:
                    if retry==4:raise
                    time.sleep(5*(1+retry))
            with np.load(io.BytesIO(output)) as b:save_npz(dest,{k:b[k] for k in b.files})
            save_json(receipt,dict(sources=sign,output=digest(dest),issue=proof['release'],implementation=sha256(implementation.encode()).hexdigest()))
        meta=json.loads(receipt.read_text());checked(dest,meta['output'])
        if meta['sources']!=sign or meta['issue']!=proof['release']:raise ValueError('Different stored native pair')
        manifests[c+'/'+str(f)]=digest(receipt);point_files[c].append(dest)
        print(c,f,meta['output'],flush=True)
    with np.load(root/'conventional.npz') as b:ids=b['ids']
    matrices={}
    for prefix in ('','riana_'):
        outcomes=[];counts=[]
        for c in cultures:
            runs=[]
            for p in point_files[c]:
                with np.load(p) as b:runs.append((b[prefix+'gene'],b[prefix+'sequence'],b[prefix+'old_fraction']))
            y,n=pool_backbones(ids,runs);outcomes.append(y);counts.append(n)
        matrices[prefix+'old_fraction']=np.column_stack(outcomes);matrices[prefix+'support']=np.column_stack(counts)
    out=root/'outcomes/colorado.npz'
    save_npz(out,dict(ids=ids,**matrices,cultures=np.array(cultures)))
    save_json(out.with_suffix('.json'),dict(issue_release=proof['release'],outcome=digest(out),preparations=cultures,fractions=manifests,
        measured=np.isfinite(matrices['old_fraction']).sum(0).tolist(),minimum_distinct_backbones=2))


if __name__=='__main__':run(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
