"""Recompute the primary and isogenic rankings independently from their saved per-replicate values."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from f147t_colon_forecast import STUDY


def verify(root):
    folder=root/'analyses'/STUDY
    report=json.loads((folder/'scores.json').read_text())
    with np.load(folder/'assay_depletion.npz') as measurements:
        valid={gene:i for i,(gene,n) in enumerate(zip(measurements['genes'],measurements['guide_counts'])) if n>=2}
        assay=measurements['replicate_scores']
    verified=0
    worst=0.
    for panel,filename in [('all','all_forecasts.npz'),('trplet_shared','shared_forecasts.npz')]:
        with np.load(folder/filename) as bank:
            target=bank['genes'].tolist()
            selected=sorted(set(target)&set(valid))
            target_index={g:i for i,g in enumerate(target)}
            pi=[target_index[g] for g in selected]
            yi=[valid[g] for g in selected]
            pred=bank['p']
            for i,method in enumerate(bank['methods']):
                for key,state in [('WT',0),('KO',1),('difference',None)]:
                    # Build each vector in alphabetical order, preserving that order for tied top hits.
                    actual=np.stack([assay[k,1][yi].mean(axis=-1) for k in (0,1)])
                    expect=pred[i,:2][:,pi]
                    y,p=(actual[state],expect[state]) if state is not None else (actual[1]-actual[0],expect[1]-expect[0])
                    rec=report[panel]['scores']['two_guides_d36_'+key][method]
                    measured=float(spearmanr(y,p).statistic) if np.ptp(p)>0 else 0.
                    diff=abs(measured-rec['spearman'])
                    if diff>1e-12 or len(selected)!=rec['observed']:
                        raise AssertionError((panel,method,key,diff))
                    if np.ptp(p)>0:
                        top=len(set(np.argsort(y,kind='stable')[:100])&set(np.argsort(p,kind='stable')[:100]))
                        if top!=rec['top100_overlap']:raise AssertionError((panel,method,key,top))
                    worst=max(worst,diff)
                    verified+=1
    rec=dict(independent_comparisons=verified,max_abs_spearman_difference=worst,
             checks=['gene identities and >=2 unique guides','both complete prediction panels',
                     'WT, KO, and KO minus WT day 36 Spearman','top 100 overlap with alphabetical tie breaks'])
    (folder/'verification.json').write_text(json.dumps(rec,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    verify(parser.parse_args().root)
