"""Verify the complete one-second acute signaling forecast and save its transportable manifest."""
import argparse
from pathlib import Path

import numpy as np

from forecast_acute_egfr_erk import CASES, CLOCKS, PLAN
from score_flat90_transfer import RESULTS,read_json,require,save,sha


def seal(directory):
    records={}
    signals={}
    for name in CASES:
        receipt=read_json(directory/(name+'.json'))
        archive=directory/(name+'.npz')
        require(receipt['dense_sha256']==sha(archive) and receipt['plan_sha256']==sha(PLAN),'Forecast identity changed')
        with np.load(archive,allow_pickle=False) as curves:
            require(np.array_equal(curves['seconds'],CLOCKS),'Second grid changed')
            signals[name]={k:curves[k].copy() for k in curves if k!='seconds'}
        for state,values in signals[name].items():
            residual,marker=state.split('_',1)
            start=receipt['intervention_start'][marker]
            sampled=receipt['arms'][residual][marker]['own_fold']
            require(values.shape==CLOCKS.shape and np.isfinite(values).all(),'Invalid complete dense signal')
            np.testing.assert_allclose(values[receipt['sampled_seconds']]/start,sampled,rtol=1e-12,atol=1e-12)
        records[name]=receipt
    errors={}
    for k,native in signals['native'].items():
        marker=k.split('_',1)[1]
        tight=signals['native_tight'][k]
        errors[k]=float(np.max(np.abs(native/records['native']['intervention_start'][marker]-
                                     tight/records['native_tight']['intervention_start'][marker])))
    require(max(errors.values())<1e-4,'Primary second-level curves fail numerical tolerance comparison')
    return dict(study='Kleiman 2011',forecast_cases=records,max_absolute_own_fold_tolerance_errors=errors,
                second_grid=[0,int(CLOCKS[-1]),1],reviewer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path)
    save(RESULTS/'acute_egfr_erk_forecast_seal.json.gz',seal(cli.parse_args().directory))
