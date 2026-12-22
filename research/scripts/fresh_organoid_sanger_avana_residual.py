"""Score patient-specific Broad depletions after removing screen strength and shared target effects."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from fresh_organoid_sanger_avana import PANELS, STUDY
from fresh_organoid_sanger_score import digest
from organoid_trplet_score import axis_map


def deviations(matrix, reference):
    out=np.full(np.shape(matrix),np.nan,dtype=float)
    for i,vector in enumerate(matrix):
        good=np.isfinite(vector)&np.isfinite(reference)
        design=np.column_stack([np.ones(good.sum()),reference[good]])
        beta=np.linalg.lstsq(design,vector[good],rcond=None)[0]
        out[i,good]=vector[good]-design@beta
    # Some genes can be missing on all patients. They carry no residual ranking information.
    count=np.isfinite(out).sum(0);center=np.divide(np.nansum(out,axis=0),count,out=np.zeros(len(count)),where=count>0)
    return out-center


def rank_pairs(truth, predicted):
    n=len(truth);pairs=np.zeros((n,n))
    for i,observed in enumerate(truth):
        good=np.isfinite(observed);left=observed[good]
        if np.ptp(left)<1e-10:continue
        left=rankdata(left);left-=left.mean();norm=np.linalg.norm(left)
        for j,estimated in enumerate(predicted):
            v=estimated[good]
            if np.ptp(v)<1e-10:continue
            v=rankdata(v);v-=v.mean();pairs[i,j]=left@v/(norm*np.linalg.norm(v))
    return pairs


def assess(root):
    study=root/'analyses'/STUDY;seal=json.loads((study/'forecast_seal.json').read_text());out={}
    with np.load(study/'inputs.npz') as inputs,np.load(study/'held.npz') as held:
        genes=inputs['genes'];prior=np.nanmedian(inputs['train_y'],axis=0);measured=held['fitness'];hgenes=held['genes'];ids=held['ids'];tissue=inputs['tissues']
    n=len(ids);lookup=np.arange(n);groups=[lookup[tissue==t] for t in np.unique(tissue) if sum(tissue==t)>1];rng=np.random.default_rng(20261205)
    assignments=np.broadcast_to(lookup,(9999,n)).copy()
    for g in groups:assignments[:,g]=g[np.argsort(rng.random((9999,len(g))),axis=1)]
    for stage in PANELS:
        path=study/f'forecast_{stage}.npz'
        if digest(path)!=seal['files'][path.name]:raise ValueError('Frozen estimates differ')
        with np.load(path) as bank:
            targets=bank['genes'];np.testing.assert_equal(bank['ids'],ids);forecasts=bank['values'];methods=bank['methods']
        ref=prior[axis_map(genes,targets)];truth=deviations(measured[:,axis_map(hgenes,targets)],ref);metrics={}
        for name,forecast in zip(methods,forecasts):
            pairs=rank_pairs(truth,deviations(forecast,ref));correct=pairs.diagonal().mean();m={'mean_residual_rank':float(correct)}
            if name in ('local_quartiles','joint_quartiles'):
                null=pairs[lookup,assignments].mean(1);m.update(shuffled_mean=float(null.mean()),p_one_sided=float((1+np.count_nonzero(null>=correct-1e-12))/10000),exchangeable=int(sum(map(len,groups))))
            metrics[name]=m
        out[stage]={'donors':n,'genes':len(targets),'methods':metrics}
    (study/'residual_sensitivity.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();assess(args.root)
