"""Recompute complete-panel differential expression from the original H1 single-cell counts."""
import argparse
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile
from io import BytesIO

import h5py
import numpy as np
from scipy.special import ndtr

from competitive_arc_reference_source import CachedFile
from competitive_luan import index, SIX


@lru_cache(maxsize=1)
def mwu_library():
    source=Path(__file__).with_name('competitive_luan_mwu.cpp')
    with tempfile.TemporaryDirectory() as work:
        binary=Path(work)/'mwu.so'
        flags=['-fopenmp'] if sys.platform=='linux' else []
        subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',*flags,str(source),'-o',str(binary)],check=True)
        library=ctypes.CDLL(str(binary))
    function=library.measure_mwu
    float_matrix=np.ctypeslib.ndpointer(dtype=np.float32,ndim=2,flags='C_CONTIGUOUS')
    ints=np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags='C_CONTIGUOUS')
    function.argtypes=[float_matrix,ints,ints,ctypes.c_int,ctypes.c_int,ctypes.c_int,
                       np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags='C_CONTIGUOUS')]
    function.restype=None
    return function


def real_mwu(values, groups):
    values=np.ascontiguousarray(values,dtype=np.float32); groups=np.ascontiguousarray(groups,dtype=np.int32)
    sizes=np.bincount(groups).astype(np.int32)
    result=np.empty((len(sizes)-1,len(values)),dtype=float)
    mwu_library()(values,groups,sizes,len(values),len(groups),len(sizes),result)
    return result


def constant_mwu(control, means, counts):
    """Compare each constant target with the actual control distribution and its exact ties."""
    n=np.asarray(counts,dtype=float); m=control.shape[1]; N=m+n
    result=np.empty_like(means,dtype=float)
    for j,row in enumerate(control):
        sorted_control=np.sort(row)
        edges=np.flatnonzero(np.diff(sorted_control)!=0)+1
        multiplicity=np.diff(np.r_[0,edges,m]).astype(float)
        reference_ties=np.sum(multiplicity*(multiplicity**2-1))
        left=np.searchsorted(sorted_control,means[:,j],side='left').astype(float)
        equal=np.searchsorted(sorted_control,means[:,j],side='right')-left
        u2=n*(2*left+equal)
        ties=reference_ties+n*(3*equal*(equal+n)+n*n-1)
        variance=n*m/12*((N+1)-ties/(N*(N-1)))
        z=np.divide(np.abs(u2-n*m)-1,2*np.sqrt(np.maximum(variance,0)),out=np.zeros_like(n),where=variance>0)
        result[:,j]=np.minimum(1.,2.*ndtr(-z))
    return result


class OriginalCounts:
    """Compact exact integer counts. Values above 255 are retained separately."""
    def __init__(self, ranges, split, targets, genes):
        with h5py.File(CachedFile(ranges,split) if isinstance(ranges,Path) else ranges,'r',rdcc_nbytes=4*1024**2) as h:
            ptr=h['X/indptr'][:].astype(np.int64)
            names=h['obs/target_gene/categories'].asstr()[:].tolist()
            ids=h['obs/target_gene/codes'][:]
            chosen=['non-targeting',*targets]
            group_index={name:i for i,name in enumerate(chosen)}
            keep=np.isin(ids,index(names,chosen))
            self.labels=np.array([group_index[names[i]] for i in ids[keep]],np.int32)
            columns=index(genes,h['var/_index'].asstr()[:])
            if len(columns)!=len(genes):raise ValueError('Incomplete original gene axis')
            columns=np.array(columns)
            self.matrix=np.empty((int(keep.sum()),len(genes)),np.uint8)
            self.totals=np.empty(int(keep.sum()),np.float32)
            high_gene=[];high_row=[];high_value=[];written=0
            for lo in range(0,len(ids),1024):
                hi=min(len(ids),lo+1024);selected=keep[lo:hi]
                if not selected.any():continue
                counts=h['X/data'][ptr[lo]:ptr[hi]]
                if counts.min()<0 or np.any(counts!=np.floor(counts)):raise ValueError('Expected raw integer counts')
                starts=ptr[lo:hi+1]-ptr[lo];lengths=np.diff(starts)
                if np.any(lengths<=0):raise ValueError('Empty original cell')
                self.totals[written:written+selected.sum()]=np.add.reduceat(counts,starts[:-1])[selected]
                elements=np.repeat(selected,lengths)
                gene=columns[h['X/indices'][ptr[lo]:ptr[hi]][elements]]
                count=counts[elements]
                rows=np.repeat(np.arange(selected.sum()),lengths[selected])
                block=self.matrix[written:written+selected.sum()];block.fill(0)
                block[rows,gene]=np.minimum(count,255).astype(np.uint8)
                high=count>255
                high_gene.append(gene[high]);high_row.append(written+rows[high]);high_value.append(count[high])
                written+=int(selected.sum())
            if written!=len(self.labels):raise ValueError('Raw cell-axis mismatch')
        self.gene=np.concatenate(high_gene);order=np.argsort(self.gene)
        self.gene=self.gene[order];self.row=np.concatenate(high_row)[order];self.value=np.concatenate(high_value)[order]

    def normalized(self,lo,hi,scale):
        values=np.ascontiguousarray(self.matrix[:,lo:hi].T,dtype=np.float32)
        left,right=np.searchsorted(self.gene,[lo,hi])
        values[self.gene[left:right]-lo,self.row[left:right]]=self.value[left:right]
        values/=self.totals[None,:]/np.float32(scale)
        return np.log1p(values,out=values)


def fold(target_mean, reference_mean):
    ref=np.expm1(reference_mean); target=np.expm1(target_mean)
    out=np.divide(target,ref,out=np.full_like(target,20),where=ref!=0)
    out=np.where((target==0)&(ref!=0),np.float32(.05),out)
    return np.where((target==0)&(ref==0),np.float32(1),out)


def repeated_mean(means, counts):
    return np.stack([np.broadcast_to(row[:,None],(len(row),int(n))).mean(axis=1)
                     for row,n in zip(means,counts)])


def prepare(raw,train_ranges,test_ranges,out):
    with ZipFile(raw/'760514_file02.zip') as z,np.load(BytesIO(z.read('reproducibility_v5/outputs/predictions_v5.npz'))) as v:
        targets=sorted(v['targets'].tolist());genes=v['genes'].tolist()
        forecasts={'Luan_V5':v['predicted_means'][index(v['targets'],targets)]}
    with np.load(raw/'official_train_means.npz') as t:
        base=t['mean'][index(t['groups'],['non-targeting'])[0],index(t['genes'],genes)]
    with np.load(raw/'kolf.npz') as k:
        ix=np.ix_(index(k['targets'],targets),index(k['genes'],genes))
        for name in SIX:forecasts[name]=np.maximum(0,base+k[name][ix]).astype(np.float32)
    with np.load(raw/'tail.npz') as k:
        ix=np.ix_(index(k['test_targets'],targets),index(k['genes'],genes))
        forecasts['centered_tail']=np.maximum(0,base+k['test'][ix]).astype(np.float32)
    print('Reading original TEST counts',flush=True)
    t=OriginalCounts(test_ranges,'test',targets,genes)
    print('Reading original TRAIN controls',flush=True)
    c=OriginalCounts(train_ranges,'train',[],genes)
    counts=np.bincount(t.labels)[1:]
    if len(c.labels)!=38176 or np.sum(t.labels==0)!=38176 or counts.sum()!=132670:raise ValueError('Wrong original H1 cells')
    keys=['real',*forecasts]
    p={k:np.empty((len(targets),len(genes)),dtype=np.float64) for k in keys}
    f={k:np.empty((len(targets),len(genes)),dtype=np.float32) for k in keys}
    masks=[t.labels==i for i in range(len(targets)+1)]
    for lo in range(0,len(genes),64):
        hi=min(lo+64,len(genes));col=slice(lo,hi)
        observed=t.normalized(lo,hi,54125.5)
        p['real'][:,col]=real_mwu(observed,t.labels)
        group_means=np.stack([np.ascontiguousarray(observed[:,mask]).mean(axis=1) for mask in masks])
        f['real'][:,col]=fold(group_means[1:],group_means[0])
        for scale,methods in ((54611.,['Luan_V5']),(53912.,[*SIX,'centered_tail'])):
            controls=c.normalized(lo,hi,scale)
            all_means=np.vstack([forecasts[name][:,col] for name in methods])
            all_p=constant_mwu(controls,all_means,np.tile(counts,len(methods)))
            control_mean=controls.mean(axis=1)
            for i,name in enumerate(methods):
                target=forecasts[name][:,col]
                p[name][:,col]=all_p[i*len(targets):(i+1)*len(targets)]
                f[name][:,col]=fold(repeated_mean(target,counts),control_mean)
        if lo%1024==0:print('Finished genes',hi,'/',len(genes),flush=True)
    np.savez_compressed(out,targets=np.asarray(targets),genes=np.asarray(genes),
                        **{'p_'+k:v for k,v in p.items()},**{'fc_'+k:v for k,v in f.items()})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ('raw','train_ranges','test_ranges','output'):cli.add_argument(field,type=Path)
    a=cli.parse_args();prepare(a.raw,a.train_ranges,a.test_ranges,a.output)
