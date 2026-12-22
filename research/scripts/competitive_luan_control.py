"""Recompute Luan's 54,611-library TRAIN non-targeting mean from the exact original count matrix."""
import argparse
from pathlib import Path

import h5py
import numpy as np
from competitive_arc_reference_source import CachedFile


def get_control(raw, output):
    with h5py.File(CachedFile(raw,'train'),'r',rdcc_nbytes=4*1024**2) as h:
        ptr=h['X/indptr'][:].astype(np.int64)
        labels=h['obs/target_gene/categories'].asstr()[:].tolist()
        codes=h['obs/target_gene/codes'][:]
        control=labels.index('non-targeting')
        genes=h['var/_index'].asstr()[:].astype(str)
        y=np.zeros(len(genes),dtype=float)
        counted=0
        for lo in range(0,len(codes),1024):
            hi=min(lo+1024,len(codes))
            selected=codes[lo:hi]==control
            if not selected.any():continue
            starts=ptr[lo:hi+1]-ptr[lo]
            counts=h['X/data'][ptr[lo]:ptr[hi]].astype(np.float32)
            cols=h['X/indices'][ptr[lo]:ptr[hi]]
            totals=np.add.reduceat(counts,starts[:-1])
            keep=np.repeat(selected,np.diff(starts))
            denominators=np.repeat(totals/np.float32(54611),np.diff(starts))[keep]
            log=np.log1p(counts[keep]/denominators)
            y+=np.bincount(cols[keep],weights=log,minlength=len(y))
            counted+=int(selected.sum())
        if counted!=38176:raise ValueError('Original training controls changed')
        np.savez_compressed(output,mean=y/counted,genes=genes,n=counted,scale=54611.)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('train_ranges',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();get_control(a.train_ranges,a.output)
