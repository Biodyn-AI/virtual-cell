"""Choose a reporter forecast on a finished horizon and predict a later, withheld horizon."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from acute_reporter_transfer import MARKERS
from late_reporter_transfer import TRAIN, candidates, series

HORIZON=(26,28,30,32,36,40,44)


def continue_forecasts(at24, later, observed24, prior_errors):
    choice=min((m for m in prior_errors if m!='no_change'),key=prior_errors.get)
    corrected={'corrected_'+m:observed24+(later[m]-at24[m]) for m in later if m!='no_change'}
    return {**corrected,'flat_24h':observed24,'past_selected':corrected['corrected_'+choice],
            'early_calibrated_donor_gap':later['calibrated_donor_gap']},choice


def freeze(directory, prior_report):
    prior=json.loads(prior_report.read_text())
    rows=[]
    for marker in MARKERS:
        clocks=(*TRAIN,24,*HORIZON)
        high,_=series(directory,'figs3','high_dose',marker,clocks)
        early,_=series(directory,'figs3','low_dose',marker,(*TRAIN,24))
        donor_high,_=series(directory,'fig2','high_dose',marker,clocks)
        donor_low,_=series(directory,'fig2','low_dose',marker,clocks)
        at24=candidates(high,early,donor_high,donor_low,24)
        previous=next(r for r in prior['rows'] if r['hour']==24 and r['marker']==marker)
        if at24!=previous['predictions'] or early[24]!=previous['observed']:
            raise ValueError('Original 24-hour calibration fails replay')
        for t in HORIZON:
            later=candidates(high,early,donor_high,donor_low,t)
            predictions,chosen=continue_forecasts(at24,later,early[24],prior['by_marker_MAE'][marker])
            rows.append(dict(marker=marker,hour=t,predictions=predictions,past_choice=chosen))
    return dict(rows=rows,prior_sha256=hashlib.sha256(prior_report.read_bytes()).hexdigest())


def score(directory, forecast):
    report=json.loads(forecast.read_text())
    rows=report['rows']
    for marker in MARKERS:
        y,n=series(directory,'figs3','low_dose',marker,HORIZON)
        for row in rows:
            if row['marker']==marker:row.update(observed=y[row['hour']],tracks=n[row['hour']])
    groups={marker:{m:mean(abs(r['observed']-r['predictions'][m]) for r in rows if r['marker']==marker)
                    for m in rows[0]['predictions']} for marker in MARKERS}
    return dict(rows=rows,by_marker_MAE=groups,MAE={m:mean(v[m] for v in groups.values()) for m in rows[0]['predictions']},
                forecast_sha256=hashlib.sha256(forecast.read_bytes()).hexdigest())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command',choices=('freeze','score'))
    cli.add_argument('directory',type=Path)
    cli.add_argument('input',type=Path)
    args=cli.parse_args()
    report=(freeze if args.command=='freeze' else score)(args.directory,args.input)
    print(json.dumps(report,sort_keys=True,indent=2,allow_nan=False))
