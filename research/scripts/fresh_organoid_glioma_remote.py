"""Stream only the Richards H5AD slices on the remote CPU and retain original count blocks."""
import argparse
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.request

import h5py
import numpy as np
from scipy.sparse import csr_matrix,save_npz

URL='https://datasets.cellxgene.cziscience.com/230c8701-7291-4dd5-bf36-688490c681ee.h5ad'
ETAG='"94c0cd48893c88a652a3bfa2a0561213-1339"'


class PublishedRanges(io.RawIOBase):
    """Seek over the versioned public H5AD using checked, cached HTTP byte ranges."""
    def __init__(self):
        self.pos=0;self.size=11224714727;self.page=2**20;self.transferred=0

    def seekable(self):return True

    def tell(self):return self.pos

    def seek(self,offset,whence=0):
        self.pos=[0,self.pos,self.size][whence]+offset
        if self.pos<0:raise ValueError('Negative seek')
        return self.pos

    @lru_cache(maxsize=48)
    def block(self,index):
        start=index*self.page;end=min(start+self.page,self.size)-1
        req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}','If-Match':ETAG})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req,timeout=30) as resp:
                    if resp.status!=206 or resp.headers.get('ETag')!=ETAG or resp.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':
                        raise ValueError('Published byte range or version differs')
                    body=resp.read()
                if len(body)!=end-start+1:raise IOError('Short H5AD range')
                self.transferred+=len(body);return body
            except OSError:
                if attempt==2:raise
                time.sleep(1)

    def readinto(self,target):
        remaining=min(len(target),self.size-self.pos);view=memoryview(target);offset=0
        while offset<remaining:
            index,inner=divmod(self.pos,self.page);chunk=self.block(index);n=min(len(chunk)-inner,remaining-offset)
            view[offset:offset+n]=chunk[inner:inner+n];self.pos+=n;offset+=n
        return offset


def labels(frame,key):
    field=frame[key]
    if isinstance(field,h5py.Dataset):return field.asstr()[:]
    code=field['codes'][:];categories=field['categories'].asstr()[:]
    return np.where(code>=0,categories[np.maximum(code,0)],'')


def recover(destination):
    destination.mkdir(parents=True,exist_ok=True);parts=destination/'rna_parts';parts.mkdir(exist_ok=True)
    remote=PublishedRanges()
    with h5py.File(remote) as h5:
        o=h5['obs'];richards=o['author/categories'].asstr()[:].tolist().index('Richards2021');ix=np.flatnonzero(o['author/codes'][:]==richards)
        donors,who=np.unique(labels(o,'donor_id')[ix],return_inverse=True);malignant=labels(o,'annotation_level_1')[ix]=='Neoplastic'
        if (len(ix),len(donors),int(malignant.sum()))!=(79178,17,44194):raise ValueError('Unexpected cohort')
        var=h5['raw/var'];genes=labels(var,'feature_name').astype(str);stable=labels(var,'_index').astype(str)
        matrix=h5['raw/X'];ptr=matrix['indptr'][:];counts=np.zeros((2,len(donors),len(genes)),dtype='i8');ncells=np.zeros((2,len(donors)),dtype='i8');checksums={}
        regions=np.split(np.arange(len(ix)),np.flatnonzero(np.diff(ix)!=1)+1)
        for region in regions:
            for i in range(0,len(region),2048):
                local=region[i:i+2048];rows=ix[local];lo,hi=rows[0],rows[-1]+1;chunk=slice(ptr[lo],ptr[hi])
                v=matrix['data'][chunk];indices=matrix['indices'][chunk];indptr=ptr[lo:hi+1]-ptr[lo]
                if np.any(v<0) or not np.isfinite(v).all() or not np.array_equal(v,np.rint(v)):raise ValueError('Expected raw UMI counts')
                raw=csr_matrix((v,indices,indptr),shape=(len(local),len(genes)));path=parts/f'rows_{lo}_{hi}.npz';save_npz(path,raw)
                checksums[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
                integers=raw.astype('i8')
                for key,mask in enumerate([malignant[local],np.ones(len(local),bool)]):
                    for d in np.unique(who[local][mask]):
                        subset=(who[local]==d)&mask
                        counts[key,d]+=np.asarray(integers[subset].sum(axis=0)).ravel();ncells[key,d]+=int(subset.sum())
                print(f'Archived {path.name}, received {remote.transferred:,} bytes',flush=True)
    if ncells.sum(1).tolist()!=[44194,79178]:raise ValueError('Lost cells')
    np.savez_compressed(destination/'cell_axes.npz',selected=ix,donor_idx=who,malignant=malignant,genes=genes,stable=stable,donors=donors.astype(str))
    checksums['../cell_axes.npz']=hashlib.sha256((destination/'cell_axes.npz').read_bytes()).hexdigest()
    np.savez_compressed(destination/'raw_counts.npz',genes=genes,stable=stable,counts=counts,ncells=ncells,donors=donors.astype(str))
    receipt=dict(original=URL,etag=ETAG,original_bytes=remote.size,bytes_received=remote.transferred,raw_parts=checksums,profile_sha256=hashlib.sha256((destination/'raw_counts.npz').read_bytes()).hexdigest(),neoplastic_cells=int(ncells[0].sum()),all_cells=int(ncells[1].sum()),donors=donors.tolist(),cells_per_donor=ncells.tolist())
    (destination/'rna_recovery.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('destination',type=Path);args=p.parse_args();recover(args.destination)
