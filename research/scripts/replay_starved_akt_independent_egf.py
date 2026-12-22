"""Replay the externally measured EGF dose/time series after a starvation-specific basal lipid fit."""
import argparse
from math import log2
from pathlib import Path
from statistics import mean

from fit_starved_akt_dynamic_range import OUT as CALIBRATION
from forecast_lyashenko_hgf import FIRST_DOSES, FIRST_TIMES
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_lyashenko_hgf import SOURCE_HASHES, first_step

OUT=RESULTS/'starved_akt_lyashenko_retrospective.json.gz'
PRIOR=RESULTS/'lyashenko_akt_independent_transfer.json.gz'


def raw_fold_audit(observed, predicted, doses, clocks):
    require(len(observed)==len(predicted)==len(doses) and doses[0]==clocks[0]==0, 'Wrong assay axes')
    def relative(matrix):
        require(all(len(row)==len(clocks) and min(row)>0 for row in matrix),'Invalid raw stocks or fluorescence')
        return {str(d):[v/base for v,base in zip(row,matrix[0])] for d,row in zip(doses,matrix) if d>0}
    obs,pred=relative(observed),relative(predicted)
    errors=[abs(log2(y/x)) for k,row in obs.items() for x,y in zip(row[1:],pred[k][1:])]
    return dict(observed=obs,predicted=pred,mean_absolute_log2_error=mean(errors))


def run(assay_path):
    from scipy.io import loadmat
    from fit_erk_rna_response import solve
    from fit_hgf_signal_availability import trajectory
    from forecast_cdkn1b_akt import model_xml
    from forecast_met_plc_transfer import kinetic_state
    from hashlib import sha256
    require(sha(assay_path)==SOURCE_HASHES['pakt_timecourses_first_step.mat'], 'Changed original experimental matrix')
    prior=read_json(PRIOR)['EGF_first_step']['nominal'];cal=read_json(CALIBRATION)
    native_path=RESULTS/'lyashenko_akt_nominal.json.gz'
    native=read_json(native_path)
    xml=model_xml()
    require(sha256(xml.encode()).hexdigest()==cal['model_sha256']==native['sbml_sha256'], 'Different parent cell')
    tol=1e-9
    rhs,_,w=kinetic_state(xml,20,tol)
    require(float(rhs.roadrunner['k1811'])==5e-6,'Unexpected constitutive source')
    rhs.roadrunner['k1811']=5e-6*cal['fit']['activity']
    starved=solve(rhs,rhs.initial_state.copy(),[0,1200],tol).y[:,-1]
    stocks={}
    for dose in FIRST_DOSES:
        states=trajectory(rhs,starved,'E',dose*1.56/10,FIRST_TIMES,tol)
        stocks[str(dose)]={k:(w[k]@states).tolist() for k in ('known_S473_AKT','undetermined_mono_AKT','total_AKT')}
    assay=loadmat(assay_path)
    predictions={'native':native['first_step_nmol'],'starvation_basal':stocks}
    summaries={}
    for name,series in predictions.items():
        scored=first_step({'first_step_nmol':series},assay)
        # The authors' response shapes subtract the untreated fluorescence at the same clock.
        observed=scored['measured'];pred=[series[str(d)]['known_S473_AKT'] for d in FIRST_DOSES]
        summaries[name]=dict(registered_shape=scored,raw_fluorescence_sensitivity=raw_fold_audit(observed,pred,FIRST_DOSES,FIRST_TIMES))
    require(summaries['native']['registered_shape']==prior,'Prior independent scores failed exact readback')
    return dict(summaries=summaries,model_sha256=cal['model_sha256'],baseline_activity=cal['fit']['activity'],
                candidate_amounts=stocks,source_sha256={p.name:sha(p) for p in [assay_path,PRIOR,native_path,CALIBRATION,Path(__file__)]})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('assay',type=Path)
    save(OUT,run(cli.parse_args().assay))
