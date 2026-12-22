"""Freeze FDA model comparisons on development drugs before reading held cardiomyocyte outcomes."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd

from human_coupling_v3 import digest
from human_coupling_v3_score import MODEL, features, fit_model, score


def freeze(native_path,fda_path,original_path,output):
    if output.exists():raise ValueError('Comparator forecasts already frozen')
    original=json.loads(original_path.read_text());native=json.loads(native_path.read_text());fda=json.loads(fda_path.read_text())
    frame,_=features(native);pred=pd.DataFrame(original['predictions']).set_index(['drug','dose']);
    development=pd.DataFrame(original['development_outcomes']).set_index(['drug','dose']).value
    for name,beat in [('matched_static','3'),('dynamic','3'),('dynamic','30')]:
        base=fda['vehicle']['apd'][beat]
        rows=[(d['drug'],d['dose'],d['apd'][beat]) for d in fda['rows'] if d['mode']==name]
        raw=pd.DataFrame(rows,columns=['drug','dose','value']).set_index(['drug','dose']).value.reindex(pred.index)
        if len(rows)!=len(frame):raise ValueError('Missing FDA condition')
        model=f'fda_{name}_{beat}';frame['native_full']=raw.fillna(base)-base;pred[model]=frame.native_full
        for key,fit_name in [('scaled','native_calibrated'),('plus_channels',MODEL)]:
            mode=model+'_'+key
            pred[mode],original['fit'][mode]=fit_model(frame,base,development,fit_name)
        original['fit'][model]=dict(development_drug_cv_mae=float(abs(pred[model].loc[development.index]-development).groupby(level='drug').mean().mean()))
    original.update(fda_file_sha256=digest(fda_path),parent_freeze_sha256=digest(original_path),
                    comparator_frozen_utc=datetime.now(timezone.utc).isoformat(),predictions=pred.reset_index().to_dict('records'))
    original['training_selected_competitor']=min((k for k in original['fit'] if k!=MODEL),key=lambda k:original['fit'][k]['development_drug_cv_mae'])
    output.write_text(json.dumps(original,indent=2,allow_nan=False)+'\n')
    print(len(pred),'conditions and',len(pred.columns),'complete forecasts')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('native','fda','original','out'):p.add_argument(key,type=Path)
    a=p.parse_args();freeze(a.native,a.fda,a.original,a.out)
