"""Freeze larger conventional-cell comparators before scoring four-screen predictions."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from organoid_assay_bridge import ridge
from organoid_fewshot_v3 import STUDY, read_inputs, calibration_blocks, tune_offset
from organoid_fitness_score import patient_means
from organoid_trplet import digest
from organoid_trplet_score import axis_map


def freeze(root):
    a=root/'analyses'; study=a/STUDY;signed=study/'additional_seal.json'
    if signed.exists():raise ValueError('Additional conventional predictions already frozen')
    rna,targets,cohorts,y=read_inputs(root)
    with np.load(study/'adherent.npz') as b:genes=b['genes']
    ctrl=root/'source-archives/2026-12-05-broad-nextgen-index/control_433_gene_mean.npz'
    with np.load(ctrl) as f:control=f['mean'][axis_map(f['symbol'],genes)]
    prior=a/'2026-11-30-organoid-assay/priors.npz'
    with np.load(prior) as q:
        src=q['genes'];line_x=q['lx'];line_y=q['ly'][:,axis_map(src,genes)];g=axis_map(rna,src)
    x=np.vstack([q[3][:,g] for q in cohorts.values()]);p=ridge(line_x,line_y,x);prev=0;bank={}
    for key,(_,pid,_,raw) in cohorts.items():
        n=len(raw);bank[key]=patient_means(p[prev:prev+n],pid,np.unique(pid));prev+=n
    files={}
    for key,site,dkey in [('dome','broad','btrain'),('adherent','broad','btrain'),('sanger','sanger','strain')]:
        with np.load(study/(key+'.npz')) as main:
            index=axis_map(genes,main['genes']);units,observed=y[site]; groups=calibration_blocks(units);np.testing.assert_array_equal(main['blocks'],units[groups]);g=axis_map(targets,main['genes'])
        train=bank[dkey][:,index];test=bank[key][:,index];base=[test,np.broadcast_to(control[index],test.shape)];off={};parents=[]
        for b,pri in enumerate([train,np.broadcast_to(control[index],train.shape)]):
            name=['1046_conventional_ridge','433_conventional_mean'][b]
            for i,group in enumerate(groups):
                residual=observed[np.ix_(group,g)]-pri[group];avg=residual.mean(0)
                for label,w in [('zero',0),('quarter',.25),('half',.5),('three_quarters',.75),('full',1.),('loo_weight',tune_offset(residual))]:off.setdefault(name+'_'+label,[]).append(w*avg)
                off.setdefault(name+'_median_offset',[]).append(np.median(residual,axis=0))
            parents.extend([b]*7)
        path=study/(key+'_extra.npz');np.savez_compressed(path,genes=genes[index],methods=list(off),parents=parents,bases=np.array(base,dtype='f4'),offsets=np.array(list(off.values()),dtype='f4'));files[path.name]=digest(path)
    signed.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),main_seal=digest(study/'seal.json'),training_source=digest(prior),control_source=digest(ctrl),files=files),indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);freeze(cli.parse_args().root)
