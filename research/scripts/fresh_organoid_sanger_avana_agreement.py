"""Describe two-laboratory agreement among actual genome-wide measurements after all forecasts are scored."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

from fresh_organoid_sanger_avana import PANELS,STUDY,SANGER
from fresh_organoid_sanger_avana_residual import deviations,rank_pairs
from organoid_trplet_score import axis_map


def agreement(root):
    study=root/'analyses'/STUDY;sanger=root/'analyses'/SANGER
    if not (study/'independent_replay.json').is_file():raise ValueError('Forecast evaluation must already be complete')
    roster=json.loads((study/'roster_seal.json').read_text());cell=[r['cell'] for r in roster['primary']];screens=[r['screen'] for r in roster['primary']];out={}
    for key in PANELS:
        with np.load(study/f'forecast_{key}.npz') as bank:genes=bank['genes']
        with np.load(sanger/'held.npz') as raw,np.load(sanger/'inputs.npz') as hist:
            x=raw['fitness'][np.ix_(axis_map(raw['ids'],cell),axis_map(raw['genes'],genes))];xf=np.nanmedian(hist['train_y'][:,axis_map(hist['genes'],genes)],axis=0)
        with np.load(study/'held.npz') as raw,np.load(study/'inputs.npz') as hist:
            y=raw['fitness'][np.ix_(axis_map(raw['ids'],screens),axis_map(raw['genes'],genes))];yf=np.nanmedian(hist['train_y'][:,axis_map(hist['genes'],genes)],axis=0)
        corr=[]
        for a,b in zip(x,y):
            good=np.isfinite(a)&np.isfinite(b);corr.append(float(np.corrcoef(rankdata(a[good]),rankdata(b[good]))[0,1]))
        paired=rank_pairs(deviations(y,yf),deviations(x,xf));out[key]={'patients':len(cell),'genes':len(genes),'mean_rank':float(np.mean(corr)),
            'individual_rank':corr,'mean_residual_rank':float(paired.diagonal().mean()),'individual_residual_rank':paired.diagonal().tolist()}
    (study/'physical_screen_agreement.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();agreement(args.root)
