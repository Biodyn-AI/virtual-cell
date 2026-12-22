"""Construct full H1 training or validation response panels from the original cell counts."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import zlib
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control
from competitive_luan_de import OriginalCounts,real_mwu,fold
from competitive_arc_reference_source import CachedFile,RangeFile,SOURCES,SPAN


class MemoryRanges(CachedFile):
    """Verify and retain a public source's compressed ranges in RAM on disk-constrained hosts."""
    def __init__(self,split):
        import google_crc32c
        url,self.size,generation,crc=SOURCES[split]
        self.position=0;remote=RangeFile(url+'?generation='+generation,self.size)
        def page(i):
            lo=i*SPAN;return remote.fetch(lo,min(self.size,lo+SPAN))
        check=google_crc32c.Checksum();self.blocks=[]
        with ThreadPoolExecutor(max_workers=4) as pool:
            # Bound completed futures and their raw, uncompressed bytes.
            for lo in range(0,(self.size+SPAN-1)//SPAN,8):
                for b in pool.map(page,range(lo,min(lo+8,(self.size+SPAN-1)//SPAN))):
                    check.update(b);self.blocks.append(zlib.compress(b,1))
        if check.hexdigest().decode()!=crc:raise ValueError('GCS source integrity failure')

    @lru_cache(maxsize=8)
    def page(self,i):return zlib.decompress(self.blocks[i])


def measured(raw,counts_path,genes_path,split,out):
    with counts_path.open() as f:targets=sorted(r['target_gene'] for r in csv.DictReader(f))
    with np.load(genes_path) as source:genes=source['genes'].tolist()
    cells=OriginalCounts(raw,split,targets,genes)
    scale=float(np.median(cells.totals[cells.totals>0]))
    expected={'train':(150,53912.),'validation':(50,54312.)}
    if (len(targets),scale)!=expected[split]:raise ValueError('Unexpected official H1 source')
    masks=[cells.labels==i for i in range(len(targets)+1)]
    p=np.empty((len(targets),len(genes)));fc=np.empty_like(p,dtype=np.float32)
    means=np.empty((len(targets)+1,len(genes)),dtype=np.float32)
    for lo in range(0,len(genes),64):
        hi=min(len(genes),lo+64);col=slice(lo,hi)
        y=cells.normalized(lo,hi,scale)
        p[:,col]=real_mwu(y,cells.labels)
        means[:,col]=np.stack([np.ascontiguousarray(y[:,mask]).mean(axis=1) for mask in masks])
        fc[:,col]=fold(means[1:,col],means[0,col])
        if lo%4096==0:print(split,'genes',hi,'/',len(genes),flush=True)
    sig=(false_discovery_control(p.ravel(),method='bh').reshape(p.shape)<.05)
    np.savez_compressed(out,targets=np.array(targets),genes=np.array(genes),p=p,fc=fc,mean=means[1:],
                        control=means[0],significant=sig,counts=np.bincount(cells.labels)[1:],scale=scale)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('raw_ranges','counts','genes'):cli.add_argument(k,type=Path)
    cli.add_argument('split',choices=('train','validation'));cli.add_argument('output',type=Path)
    cli.add_argument('--memory-source',action='store_true')
    a=cli.parse_args();measured(MemoryRanges(a.split) if a.memory_source else a.raw_ranges,a.counts,a.genes,a.split,a.output)
