"""Audit a frozen dome model's cross-format performance against each sealed competitor."""
import argparse
import json
from pathlib import Path
import numpy as np
from organoid_adherent_score import verify_forecasts
from organoid_adherent_transfer import STUDY,registry
from organoid_recipient_calibration_score import summarize
from organoid_trplet_score import axis_map


def assess(root):
    study=root/'analyses'/STUDY
    verify_forecasts(study)
    samples=registry(root)
    with np.load(study/'outcomes.npz') as raw:
        ids=raw['ids'];y=raw['outcomes'];symbols=raw['genes']
    rows=samples.loc[ids];report={}
    for stem in ('project','shared'):
        with np.load(study/(stem+'_forecasts.npz')) as b:
            names=b['methods'].tolist();values=b['forecasts'];genes=b['genes']
            if not np.array_equal(b['ids'],ids):raise ValueError('Different model order')
        actual=y[:,axis_map(symbols,genes)]
        for label,mask in [('primary',rows.primary.to_numpy()),('all',np.ones(len(rows),bool))]:
            out=summarize(actual[mask],names,values[:,mask],rows.tissue.to_numpy()[mask],None,'anchored_433')
            out['per_donor_gain_over_static']=(np.array(out['methods']['static_433']['per_group_mae'])-out['methods']['anchored_433']['per_group_mae']).tolist()
            out['per_donor_ids']=ids[mask].tolist()
            report[stem+'_'+label]=out
    (study/'anchor_review.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    assess(parser.parse_args().root)
