"""Cache the immutable public H1 test HDF5 as individually compressed byte ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import RawIOBase
import json
from pathlib import Path
import zlib

from competitive_arc_reference_truth import BUCKET, RangeFile, SIZE


SPAN=16*1024**2
GENERATION="1765905295402700"
CRC="24c3f945"
SOURCES={"test":(BUCKET,SIZE,GENERATION,CRC),
         "train":(BUCKET.replace("test/adata_Test","train/adata_Training"),15482497461,"1765904883947296","fd9d2ba3"),
         "validation":(BUCKET.replace("test/adata_Test","validation/adata_Validation"),6928967541,"1765905029341737","11e9dd66")}


def cache(directory, split="test"):
    import google_crc32c
    url,size,generation,crc=SOURCES[split]
    directory.mkdir(parents=True,exist_ok=True)
    remote=RangeFile(url+"?generation="+generation,size)
    def get(i):
        path=directory/f"{i:04d}.z"
        start=i*SPAN;end=min(start+SPAN,size)
        if not path.exists():
            contents=remote.fetch(start,end)
            temporary=path.with_suffix(".part")
            temporary.write_bytes(zlib.compress(contents,1));temporary.replace(path)
        return len(path.read_bytes())
    N=(size+SPAN-1)//SPAN
    with ThreadPoolExecutor(max_workers=16) as pool:
        for i,_ in enumerate(pool.map(get,range(N))):
            if i%100==0: print(f"Cached {i+1}/{N} ranges",flush=True)
    check=google_crc32c.Checksum()
    for i in range(N):
        block=zlib.decompress((directory/f"{i:04d}.z").read_bytes())
        if len(block)!=min(SPAN,size-i*SPAN):raise ValueError("Range length mismatch")
        check.update(block)
    digest=check.hexdigest().decode()
    if digest!=crc:raise ValueError(f"GCS CRC-32C mismatch {digest}")
    summary=dict(size=size,generation=generation,crc32c=digest,span=SPAN,ranges=N)
    (directory/"source.json").write_text(json.dumps(summary,sort_keys=True)+"\n")


class CachedFile(RawIOBase):
    def __init__(self,path,split="test"):
        self.path=path;self.position=0
        summary=json.loads((path/"source.json").read_text())
        _,self.size,generation,crc=SOURCES[split]
        if (summary["size"],summary["generation"],summary["crc32c"])!=(self.size,generation,crc):
            raise ValueError("Wrong source or incomplete range cache")

    @lru_cache(maxsize=8)
    def page(self,index):
        return zlib.decompress((self.path/f"{index:04d}.z").read_bytes())

    def seek(self,offset,whence=0):
        self.position=offset if whence==0 else (self.position+offset if whence==1 else self.size+offset)
        return self.position

    def tell(self):return self.position

    def readinto(self,buffer):
        position=self.position;end=min(self.size,position+len(buffer));written=0
        while position<end:
            index,begin=divmod(position,SPAN);length=min(SPAN-begin,end-position)
            buffer[written:written+length]=self.page(index)[begin:begin+length]
            position+=length;written+=length
        self.position=end
        return written


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("directory",type=Path)
    cli.add_argument("--split",choices=SOURCES,default="test")
    args=cli.parse_args();cache(args.directory,args.split)
