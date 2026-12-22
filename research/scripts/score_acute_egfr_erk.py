"""Compare sealed second-resolution full-cell signals with digitized inhibitor observations."""
import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from forecast_acute_egfr_erk import response_scale
from score_flat90_transfer import RESULTS,read_json,require,save,sha

SEAL=RESULTS/'acute_egfr_erk_forecast_seal.json.gz'
ASSAY=RESULTS/'kleiman_gefitinib_signals.json'


def score_curve(seconds,amount,before_egf,measured):
    times=np.asarray(measured['minutes_after_drug'])*60.
    y=np.asarray(measured['ordinate'])
    require(len(seconds)==len(amount) and len(times)==len(y)>1 and times[0]==0 and times[-1]<=seconds[-1]
            and y[0]>0 and np.all(np.diff(times)>0) and np.isfinite(y).all(),'Invalid published response or time grid')
    interpolated=np.interp(times,seconds,amount)
    induced=response_scale(interpolated,before_egf)
    require(induced is not None,'Invalid pre-EGF-adjusted model readout')
    fold=(interpolated/interpolated[0]).tolist()
    normalized=(y/y[0]).tolist()
    def loss(predicted,observed):
        return mean(abs(a-b) for a,b in zip(predicted[1:],observed[1:]))
    return dict(seconds=times.tolist(),published_ordinate=y.tolist(),measured_drug_start_fold=normalized,
                pre_EGF_subtracted=induced,own_start_model_fold=fold,
                induced_mae_drug_start_normalized=loss(induced,normalized),induced_mae_printed_ordinate=loss(induced,y),
                own_mae_drug_start_normalized=loss(fold,normalized),constant_mae=loss([1.]*len(y),normalized))


def study(directory):
    require(sha(SEAL)=='fb15a5587728a2ed0c31de30505d87d2f373ed6307d0d20b1170df3a86a1f0b5','Numerical seal changed')
    forecast=read_json(SEAL)
    observed=read_json(ASSAY)
    require(observed['EGF_ng_ml']==100 and observed['gefitinib_uM']==10 and observed['minutes_after_EGF_until_drug']==10,
            'Assay exposure mismatch')
    scores={}
    for name,record in forecast['forecast_cases'].items():
        source=directory/(name+'.npz')
        require(sha(source)==record['dense_sha256'],'One-second signaling forecast changed')
        with np.load(source,allow_pickle=False) as dense:
            selected={}
            for marker,channel in [('pEGFR','EGFR_pY1173'),('ppERK','ERK_pT202_Y204')]:
                measurement=observed['assays'][channel]
                arms={}
                for residual in record['arms']:
                    curve=dense[residual+'_'+marker]
                    comparisons=[score_curve(dense['seconds'],curve,record['baseline'][marker],r)
                                 for r in measurement['threshold_size_sensitivity'].values()]
                    errors=[c['induced_mae_drug_start_normalized'] for c in comparisons]
                    arms[residual]=dict(primary=score_curve(dense['seconds'],curve,record['baseline'][marker],measurement['primary']),
                                        extraction_sensitivity_mae_range=[min(errors),max(errors)],
                                        induction_half_seconds=record['arms'][residual][marker]['induced_half_seconds'])
                selected[marker]=arms
            scores[name]=selected
    return dict(assay_sha256=sha(ASSAY),seal_sha256=sha(SEAL),scorer_sha256=sha(Path(__file__)),scores=scores)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path)
    save(RESULTS/'acute_egfr_erk_external_score.json.gz',study(cli.parse_args().directory))
