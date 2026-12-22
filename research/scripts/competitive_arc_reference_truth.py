"""Read the organizer's H1 test file with immutable range requests and aggregate on RunPod."""
import argparse
from functools import lru_cache
from io import RawIOBase
import time
from urllib.request import Request, urlopen

import h5py
import numpy as np


BUCKET="https://storage.googleapis.com/arc-institute-virtual-cell-atlas/virtual-cell-challenge/2025/test/adata_Test.h5ad"
SIZE=11950739168


class RangeFile(RawIOBase):
    """Sparse access for HDF5 metadata; large uncompressed datasets can use direct byte ranges."""
    def __init__(self,url,size):
        self.url=url;self.size=size;self.position=0

    def fetch(self,lo,hi):
        for attempt in range(5):
            try:
                request=Request(self.url,headers={"Range":f"bytes={lo}-{hi-1}"})
                with urlopen(request,timeout=80) as stream:
                    expected=f"bytes {lo}-{hi-1}/{self.size}"
                    if stream.status!=206 or stream.headers.get("Content-Range")!=expected:
                        raise ValueError("Server returned an unexpected object range")
                    block=stream.read()
                if len(block)!=hi-lo:raise ValueError("Short object range")
                return block
            except (TimeoutError,OSError):
                if attempt==4:raise
                time.sleep(1+attempt)

    @lru_cache(maxsize=96)
    def page(self,page):
        low=page*262144
        return self.fetch(low,min(low+262144,self.size))

    def seek(self,offset,whence=0):
        self.position=offset if whence==0 else (self.position+offset if whence==1 else self.size+offset)
        return self.position

    def tell(self):return self.position

    def readinto(self,buffer):
        low=self.position;high=min(self.size,low+len(buffer))
        if high==low:return 0
        if high-low>=262144:
            block=self.fetch(low,high)
        else:
            block=b"".join(self.page(i) for i in range(low//262144,(high-1)//262144+1))
            start=low%262144;block=block[start:start+high-low]
        buffer[:len(block)]=block
        self.position=high
        return len(block)


def describe(f):
    print(list(f),flush=True)
    for key in ("X","obs","var"):
        g=f[key];print(key,list(g.keys()) if isinstance(g,h5py.Group) else g.shape,dict(g.attrs),flush=True)
    for k in ("X/data","X/indices","X/indptr","obs/target_gene","obs/gene","obs/UMI_count","obs/total_counts"):
        if k in f:
            d=f[k];print(k,(d.shape,str(d.dtype),d.compression,d.chunks,d.id.get_offset()) if isinstance(d,h5py.Dataset) else list(d),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",nargs="?",default=BUCKET)
    a=p.parse_args()
    with h5py.File(RangeFile(a.source,SIZE) if a.source.startswith("https:") else a.source,"r") as source:describe(source)
