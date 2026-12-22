"""Bound DE overlap over equally ranked predicted genes at the real significant-gene cutoff."""
import argparse
from pathlib import Path
import numpy as np
from scipy.stats import false_discovery_control
from competitive_crispri import dump


def cutoff_bounds(truth,significant,score):
    n=int(truth.sum())
    if n==0:return 0.,0.,0
    indices=np.flatnonzero(significant)
    if len(indices)<=n:
        value=float(truth[indices].sum()/n)
        return value,value,0
    cutoff=np.partition(score[indices],len(indices)-n)[-n]
    above=significant&(score>cutoff);ties=significant&(score==cutoff)
    needed=n-int(above.sum());hit=int(truth[above].sum());possible=int(truth[ties].sum())
    return (hit+max(0,needed-(int(ties.sum())-possible)))/n,(hit+min(needed,possible))/n,int(ties.sum())


def run(path,precision):
    with np.load(path,allow_pickle=False) as a,np.load(precision,allow_pickle=False) as q:
        def significant(key):
            p=a['p_'+key];p.ravel()[q['i_'+key]]=q['p_'+key]
            return false_discovery_control(p.ravel()).reshape(p.shape).astype(np.float32)<.05
        true=significant('real');out={}
        for key in ('Luan_V5','centered_tail'):
            selected=significant(key);importance=np.abs(np.log2(a['fc_'+key].astype(np.float32)))
            values=np.asarray([cutoff_bounds(t,s,v) for t,s,v in zip(true,selected,importance)])
            out[key]=dict(macro_min=float(values[:,0].mean()),macro_max=float(values[:,1].mean()),
                          perturbations_with_nontrivial_bounds=int((values[:,0]!=values[:,1]).sum()),max_tied_at_cutoff=int(values[:,2].max()))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('stats','precision','out'):p.add_argument(k,type=Path)
    a=p.parse_args();dump(a.out,run(a.stats,a.precision))
