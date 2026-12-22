"""Compare the revised source-only predictor against the 14 previously scored methods."""
import argparse
import json
from pathlib import Path
import numpy as np
from ding_rg_score import score as ding_score
from ucla_npc_score import digest, score as ucla_score
from neural_transfer_v2_score import align


def diagnostics(bank, old_forecast, observed, study):
    with np.load(bank) as source, np.load(old_forecast) as old, np.load(observed) as o:
        old_bank={k:old[k] for k in old}
        predictions,_=align(source,old['targets'].tolist(),old['genes'].tolist())
        changed=source['methods'].tolist().index('regulated_transfer')
        old_bank['methods']=np.r_[old_bank['methods'],np.array(['regulated_transfer'])]
        old_bank['predictions']=np.concatenate([old_bank['predictions'],predictions[changed:changed+1]])
        report=ucla_score(old_bank,o,'regulated_transfer','well') if study=='ucla' else ding_score(old_bank,o)
        return dict(study=study,genes=report['gene_count'],targets=report.get('targets',old_bank['targets'].tolist()),
                    metrics={m:{k:v[k] for k in ('mae','identity_margin','targets')} for m,v in report['methods'].items()},
                    forecast_sha256=digest(bank),observation_sha256=digest(observed))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    out={}
    for tag,legacy,obs in [('ucla','competitive_ucla_forecasts','ucla_npc_observed'),('ding','ding_rg_forecasts','ding_rg_observed')]:
        out[tag]=diagnostics(args.bank,args.root/(legacy+'.npz'),args.root/(obs+'.npz'),tag)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
