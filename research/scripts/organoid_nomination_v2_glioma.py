"""Score the fixed <=25% historical prevalence nomination endpoint in the independent GSC studies."""
import argparse
import json
from pathlib import Path
import numpy as np
from fresh_organoid_glioma_score import load_forecasts,score_panel
from organoid_nomination_v2 import STUDY
from organoid_trplet import digest


def score(root):
    a=root/'analyses'
    study=a/'2026-12-05-fresh-glioma'
    output=a/STUDY
    ids,bank=load_forecasts(study)
    forecast=output/'fresh_glioma.npz'
    with np.load(forecast) as b:
        uncommon=set(b['genes'][b['frequency']<=.25])
    source=json.loads((study/'actual_sources.json').read_text())
    report={}
    for endpoint in ('macleod_focused','richards_normalized','richards_raw'):
        fname=study/('actual_'+endpoint+'.npz')
        if digest(fname)!=source[endpoint]['matrix_sha256']:
            raise ValueError('Experimental matrix changed')
        with np.load(fname) as b:
            axis=b['genes']
            cols=np.isin(axis,list(uncommon))
            screen=(b['donors'],axis[cols],b['fitness'][:,cols])
        report[endpoint]={}
        for profile in ('neoplastic','culture'):
            for mode in ('all_models','expanded'):
                panel=score_panel(screen,profile,bank,ids,include_trplet=mode=='all_models')
                if panel:
                    report[endpoint][profile+'_'+mode]=panel
    result=dict(forecast_sha256=digest(forecast),global_sha256=digest(study/'global_seal.json'),
                outcome_hashes={k:v['matrix_sha256'] for k,v in source.items()},panels=report)
    (output/'fresh_glioma_scores.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    score(p.parse_args().root)
