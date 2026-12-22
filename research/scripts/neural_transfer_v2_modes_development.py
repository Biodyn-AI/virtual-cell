"""Descriptive source-study diagnostics with mode tuning performed in the other lab."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import numpy as np
from neural_transfer_v2 import paired_forecasts
from neural_transfer_v2_h9 import column_index,pilot_law
from neural_transfer_v2_modes import predict
from neural_transfer_v2_score import metrics


def compare(x,genes,variability,original,parameters):
    endpoints={};trials=0
    for pair in combinations(range(len(x)),2):
        pilot=x[list(pair)];held=x[[k for k in range(len(x)) if k not in pair]]
        methods={'unchanged':np.zeros_like(x[0])}
        methods.update(paired_forecasts(pilot,variability))
        methods['historical_pilot']=pilot_law(pilot,variability,original)
        methods['cross_gene_modes_from_other_lab']=predict(pilot,genes,variability,parameters)
        for name,prediction in methods.items():
            e,m=metrics(held,prediction)
            endpoints.setdefault(name,np.zeros(2))
            endpoints[name]+=[e.mean(),m.mean()]
        trials+=1
    return {k:dict(mae=float(v[0]/trials),identity=float(v[1]/trials)) for k,v in endpoints.items()}


def run(hon,early,late,bank,fit,output):
    fitted=json.loads(fit.read_text())
    with np.load(bank) as f:
        genes=f['genes'].tolist();v=f['variability'];original=f['pilot_parameters']
    with np.load(hon) as h,np.load(early) as e,np.load(late) as l:
        raw={'hon':h['npc'][:,:,column_index(h['genes'],genes)].astype(float),
             'ucla':np.concatenate([e['observed'],l['observed']])[:,:,column_index(e['genes'],genes)]}
    summary={}
    for lab,other in [('hon','ucla'),('ucla','hon')]:
        grid=np.array(fitted['sources'][other]['relative_mae']);i,j=np.unravel_index(grid.argmin(),grid.shape)
        parameters=dict(rank=fitted['ranks'][i],mode_weight=fitted['weights'][j],historical_pilot=original.tolist())
        summary[lab]=dict(other_lab=other,parameters=parameters,methods=compare(raw[lab],genes,v,original,parameters))
    output.write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('hon','early','late','bank','fit','output'):p.add_argument(arg,type=Path)
    run(**vars(p.parse_args()))
