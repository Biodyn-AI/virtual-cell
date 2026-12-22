"""Test repeated, fixed H1 prediction means against the original TRAIN-control cells."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import numpy as np

from competitive_crispri import load
from competitive_luan_de import OriginalCounts,constant_mwu,fold,repeated_mean


def generate(bank_path,seal_path,ranges,counts_path,split,out,selection=None):
    seal=load(seal_path)
    methods=seal['methods'] if split in ('validation','oof') else [load(selection)['physical']]
    with np.load(bank_path,allow_pickle=False) as bank:
        for k in ['genes','control',split+'_targets',*(split+'_mean_'+m for m in methods)]:
            if sha256(bank[k].tobytes()).hexdigest()!=seal['arrays'][k]:raise ValueError('Frozen prediction input changed')
        genes=bank['genes'].tolist();targets=bank[split+'_targets'].tolist()
        means={m:bank[split+'_mean_'+m] for m in methods}
        means['unchanged']=np.broadcast_to(bank['control'],(len(targets),len(genes)))
    with counts_path.open() as stream:num={r['target_gene']:int(r['n_cells']) for r in csv.DictReader(stream)}
    if set(num)!=set(targets):raise ValueError('Original split counts differ')
    ns=np.array([num[t] for t in targets]);nt=len(targets)
    cells=OriginalCounts(ranges,'train',[],genes)
    p={k:np.empty((nt,len(genes))) for k in means};fc={k:np.empty((nt,len(genes)),np.float32) for k in means}
    for lo in range(0,len(genes),64):
        hi=min(lo+64,len(genes));col=slice(lo,hi)
        control=cells.normalized(lo,hi,53912.)
        reference=control.mean(axis=1)
        stacked=np.vstack([m[:,col] for m in means.values()])
        all_p=constant_mwu(control,stacked,np.tile(ns,len(means)))
        for i,(k,m) in enumerate(means.items()):
            p[k][:,col]=all_p[i*nt:(i+1)*nt];fc[k][:,col]=fold(repeated_mean(m[:,col],ns),reference)
    np.savez_compressed(out,targets=np.array(targets),genes=np.array(genes),**{'p_'+k:v for k,v in p.items()},
                        **{'fc_'+k:v for k,v in fc.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('bank','seal','train_ranges','counts'):parser.add_argument(k,type=Path)
    parser.add_argument('split',choices=('oof','validation','test'));parser.add_argument('out',type=Path)
    parser.add_argument('--selection',type=Path)
    a=parser.parse_args();generate(a.bank,a.seal,a.train_ranges,a.counts,a.split,a.out,a.selection)
