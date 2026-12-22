"""Extract physically indexed MYC RNA estimates for the two late protein studies."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import time
import urllib.request

from score_dusp6_gse282654 import SAMPLES
from score_flat90_transfer import RESULTS,read_json,require,save,sha

OBJECTS={
    'transcript':(200012604452,'"0202cdd99271f172c484b25f830df9b3-5961"'),
    'tpm':(395538239196,'"abcc6f724f1719a170093fad0cb81ef3-5894"'),
}


class CapturedObject(io.RawIOBase):
    """Cache complete HTTP ranges so HDF5 metadata and selected entries can be replayed offline."""
    block = 1<<18

    def __init__(self, level, directory, offline):
        super().__init__()
        self.size,self.etag=OBJECTS[level]
        self.url=f'https://s3.k8s.maayanlab.cloud/archs4/files/human_{level}_v2.latest.h5'
        self.folder=directory/level
        self.folder.mkdir(parents=True,exist_ok=True)
        self.offline=offline
        self.pos=0
        self.cache={}

    def seek(self,offset,whence=0):
        self.pos=offset+(self.pos if whence==1 else self.size if whence==2 else 0)
        require(0<=self.pos<=self.size,'Invalid HDF5 seek')
        return self.pos

    def tell(self):
        return self.pos

    def block_bytes(self,index):
        if index in self.cache:
            return self.cache[index]
        start=index*self.block;end=min(self.size,start+self.block)-1
        path=self.folder/f'{index}.range'
        if not path.exists():
            require(not self.offline,'Offline source lacks an enrolled range')
            request=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}','If-Match':self.etag})
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(request,timeout=40) as response:
                        require(response.status==206 and response.headers['ETag']==self.etag and
                                response.headers['Content-Range']==f'bytes {start}-{end}/{self.size}','Range or source version mismatch')
                        body=response.read()
                    require(len(body)==end-start+1,'Short HTTP range')
                    stage=path.with_suffix('.transfer');stage.write_bytes(body);stage.replace(path)
                    break
                except OSError:
                    if attempt==3:raise
                    time.sleep(1+attempt)
        body=path.read_bytes()
        require(len(body)==end-start+1,'Incomplete retained range')
        if len(self.cache)>=128:
            self.cache.pop(next(iter(self.cache)))
        self.cache[index]=body
        return body

    def readinto(self, buffer):
        begin=self.pos;end=min(self.size,begin+len(buffer))
        while self.pos<end:
            index,within=divmod(self.pos,self.block)
            segment=self.block_bytes(index)
            n=min(len(segment)-within,end-self.pos)
            buffer[self.pos-begin:self.pos-begin+n]=segment[within:within+n]
            self.pos+=n
        return end-begin


def sample_positions(values,wanted):
    # The accession vector is read in full. Its capture order is not an identifier.
    keys={s.encode():s for s in wanted};positions={}
    for i,value in enumerate(values):
        if value in keys:
            gsm=keys[value]
            require(gsm not in positions,'Duplicate enrolled GSM in archived matrix')
            positions[gsm]=i
    return positions,sorted(set(wanted)-positions.keys())


def extract(level,directory,offline):
    import h5py
    gross=read_json(RESULTS/'myc_late_rna_evaluation.json')
    cohorts={'Gross':{'GSM'+g:'GSE152409' for g,s in gross['samples'].items() if s['hour']==24},
             'McLean':{s['GSM']:'GSE282654' for s in SAMPLES}}
    expected={g:series for study in cohorts.values() for g,series in study.items()}
    source=CapturedObject(level,directory,offline)
    with h5py.File(source,'r') as h:
        sample=h['meta/samples'];t=h['meta/transcripts']
        rows=[i for i,g in enumerate(t['ensembl_gene'][:]) if g==b'ENSG00000136997']
        require(rows and all(symbol==b'MYC' for symbol in t['symbol'][rows]),'MYC gene identity mismatch')
        tx=[x.decode() for x in t['ensembl_id'][rows]]
        require(len(set(tx))==len(tx),'Duplicated annotated transcript')
        positions,missing=sample_positions(sample['geo_accession'][:],expected)
        readings={}
        for gsm,i in positions.items():
            series=sample['series_id'][i].decode()
            require(expected[gsm] in series.split(',') or series==expected[gsm],'GSM belongs to unexpected GEO series')
            require(sample['sample'][i].decode()==gsm,'Two sample identifiers differ')
            values=h['data/expression'][rows,i].tolist()
            require(all(v>=0 for v in values),'Negative estimate')
            readings[gsm]=dict(column=i,series=series,title=sample['title'][i].decode(),values=dict(zip(tx,values)))
        shape=list(h['data/expression'].shape)
        version=h['meta/info/version'][()].decode('utf-8')
    files={p.name:sha(p) for p in sorted(source.folder.glob('*.range'))}
    return dict(level=level,url=source.url,etag=source.etag,source_bytes=source.size,shape=shape,
                archive_version=version,transcript_row=dict(zip(tx,rows)),samples=readings,missing=missing,
                ranges=dict(block_bytes=source.block,count=len(files),sha256=files,
                            manifest_sha256=sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()),source_sha256=sha(Path(__file__)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('level',choices=OBJECTS);parser.add_argument('source',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    save(args.output,extract(args.level,args.source,args.offline))
