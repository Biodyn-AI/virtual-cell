"""Check float32 PDEX decisions near the panel-wide FDR boundary using original SciPy MWU."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import false_discovery_control, mannwhitneyu

from competitive_crispri import dump
from competitive_luan import index, SIX
from competitive_luan_de import OriginalCounts


def candidates(p, seed):
    reject=false_discovery_control(p.ravel(),method='bh')<.05
    threshold=.05*max(1,int(reject.sum()))/p.size
    # Check every nominal p value within 5% of the FDR boundary, plus 300 distant controls.
    near=(p>.95*threshold)&(p<1.05*threshold)
    rng=np.random.default_rng(seed)
    distant=rng.choice(np.flatnonzero(~near.ravel()),300,replace=False)
    check=near.copy();check.ravel()[distant]=True
    return check,near,threshold


def verify(raw,stats,train,test,patched,report):
    with ZipFile(raw/'760514_file02.zip') as z,np.load(BytesIO(z.read('reproducibility_v5/outputs/predictions_v5.npz'))) as v:
        targets=sorted(v['targets'].tolist());genes=v['genes'].tolist()
        forecasts={'Luan_V5':v['predicted_means'][index(v['targets'],targets)]}
    with np.load(raw/'official_train_means.npz') as t:
        base=t['mean'][index(t['groups'],['non-targeting'])[0],index(t['genes'],genes)]
    with np.load(raw/'kolf.npz') as k:
        ix=np.ix_(index(k['targets'],targets),index(k['genes'],genes))
        for name in SIX:forecasts[name]=np.maximum(0,base+k[name][ix]).astype(np.float32)
    with np.load(raw/'tail.npz') as t:
        ix=np.ix_(index(t['test_targets'],targets),index(t['genes'],genes))
        forecasts['centered_tail']=np.maximum(0,base+t['test'][ix]).astype(np.float32)
    with np.load(stats) as archive:
        original={k[2:]:archive[k] for k in archive.files if k.startswith('p_')}
    exact={k:v.copy() for k,v in original.items()};checks={};bands={};thresholds={}
    for n,(k,pvalues) in enumerate(original.items()):
        checks[k],bands[k],thresholds[k]=candidates(pvalues,64213+n)
    print('Direct native Float32 comparisons', {k:int(v.sum()) for k,v in checks.items()},flush=True)
    t=OriginalCounts(test,'test',targets,genes);c=OriginalCounts(train,'train',[],genes)
    members=[np.flatnonzero(t.labels==i) for i in range(len(targets)+1)]
    for lo in range(0,len(genes),64):
        hi=min(lo+64,len(genes))
        yc=t.normalized(lo,hi,54125.5)
        controls={54611:c.normalized(lo,hi,54611),53912:c.normalized(lo,hi,53912)}
        for k,check in checks.items():
            for i,j in np.argwhere(check[:,lo:hi]):
                if k=='real':
                    x=yc[j,members[i+1]];ref=yc[j,members[0]]
                else:
                    x=np.full(len(members[i+1]),forecasts[k][i,lo+j],np.float32)
                    ref=controls[54611 if k=='Luan_V5' else 53912][j]
                pv=mannwhitneyu(x,ref,use_continuity=True,alternative='two-sided').pvalue
                exact[k][i,lo+j]=float(pv) if np.isfinite(pv) else 1.
        if lo%2048==0:print('Verified genes',hi,'/',len(genes),flush=True)
    patch={};summary={}
    for k,v in exact.items():
        nominal=original[k];before=false_discovery_control(nominal.ravel())<.05;after=false_discovery_control(v.ravel())<.05
        idx=np.flatnonzero(checks[k]);flip=(before!=after)
        outside_flip=int(np.sum(flip&~bands[k].ravel()))
        if outside_flip:raise ValueError('An FDR decision changed outside the verified boundary')
        patch['i_'+k]=idx;patch['p_'+k]=v.ravel()[idx]
        summary[k]=dict(direct_checks=len(idx),near_boundary=int(bands[k].sum()),distant_checks=300,
                        nominal_significant=int(before.sum()),rechecked_significant=int(after.sum()),changed=int(flip.sum()),
                        original_threshold=thresholds[k],native_threshold=.05*after.sum()/v.size,
                        largest_absolute_p_difference=float(np.max(np.abs(v.ravel()[idx]-nominal.ravel()[idx]))))
    np.savez_compressed(patched,**patch)
    dump(report,summary)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('raw','stats','train','test','patched','report'):cli.add_argument(k,type=Path)
    a=cli.parse_args();verify(a.raw,a.stats,a.train,a.test,a.patched,a.report)
