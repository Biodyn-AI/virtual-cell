"""Characterize signed RNA predictions at two historical response thresholds."""
from hashlib import sha256
import json

import numpy as np

from audit_flat_rna_direction import agreement,window_mean
from review_carrera_rna import MINUTES,RESULTS,document,fixed_forecasts


def direction_counts(measured,predicted,threshold):
    measured,predicted=np.asarray(measured),np.asarray(predicted)
    if (measured.shape!=predicted.shape or threshold<=0 or
            not np.isfinite(measured).all() or not np.isfinite(predicted).all()):
        raise ValueError('Expected finite effects on identical endpoints')
    observed=np.where(abs(measured)>=threshold,np.sign(measured),0)
    forecast=np.where(abs(predicted)>=threshold,np.sign(predicted),0)
    return dict(n=observed.size,measured_material=int((observed!=0).sum()),
                correct_material=int(((observed==forecast)&(observed!=0)).sum()),
                opposite_material=int((observed*forecast<0).sum()),
                missed_by_near_flat_forecast=int(((observed!=0)&(forecast==0)).sum()),
                forecast_material_on_near_flat_measurement=int(((observed==0)&(forecast!=0)).sum()),
                both_near_flat=int(((observed==0)&(forecast==0)).sum()))


def score():
    path=RESULTS/'carrera_independent_score_review.json.gz'
    checked=document(path)
    historical=document(RESULTS/'flat90_targeted_direction.json.gz')
    if historical['thresholds_log2']!=[.05,.10]:
        raise ValueError('Historical direction thresholds changed')
    stock=document(RESULTS/'flat90_gupta_stock_score.json.gz',checked['official_sha256']['stock'])
    _,genes,predictions,_,_=fixed_forecasts()
    report=dict(independent_review_sha256=sha256(path.read_bytes()).hexdigest(),minutes=MINUTES,
                thresholds_log2=historical['thresholds_log2'],panels={},historical_window={})
    # Evaluate each guide and the balanced primary contrast on the identical
    # above-threshold roster. Counts retain the observed and forecast denominators.
    for panel in ('primary','repeat_misses'):
        roster=checked['panels'][panel]
        indices=[genes.index(g) for g in roster]
        by_guide=report['panels'][panel]={}
        for group in ('guide_balanced','NT1','NT2','NT1_rep1','NT1_rep2'):
            obs=np.array([stock['genes'][g]['observed'][group][1:] for g in roster])
            by_guide[group]={}
            for cutoff in report['thresholds_log2']:
                by_guide[group][str(cutoff)]={arm:direction_counts(obs,matrix[indices,1:],cutoff)
                    for arm,matrix in predictions.items() if arm not in ('pulse','four_study_empirical')}
    for gene,row in historical['genes'].items():
        fresh=window_mean(MINUTES,checked['genes'][gene]['observed_log2']) if checked['genes'][gene]['eligible'] else None
        old=[s['mean_30_120_log2'] for s in row['own_t0'].values()]
        report['historical_window'][gene]=dict(carrera_mean_30_120_log2=fresh,
            historical_mean_30_120_log2={s:r['mean_30_120_log2'] for s,r in row['own_t0'].items()},
            directions={str(threshold):dict(historical=agreement(old,threshold),
                    including_carrera=agreement([*old,fresh],threshold)) for threshold in report['thresholds_log2']})
    return report


if __name__=='__main__':
    payload=json.dumps(score(),sort_keys=True,indent=2,allow_nan=False)+'\n'
    path=RESULTS/'carrera_rna_direction_thresholds.json'
    if path.exists() and path.read_text()!=payload:
        raise ValueError('A different direction assessment already exists')
    path.write_text(payload)
