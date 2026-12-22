"""Fit effective early ERK sensitivity and delayed compensation from two registered prior drug contrasts."""
from math import exp,log,log2
from pathlib import Path

import libsbml
import numpy as np
from scipy.optimize import least_squares

from fit_erk_rna_response import background,solve
from forecast_benary_single_cell import kinase_targets
from score_flat90_transfer import RESULTS,ROOT,read_json,require,save,sha
from score_lincs_prespecified_responses import MYC,MYC_SHA
from vhcell.myc_transcription import TRANSCRIPTION_LAW
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PLAN=ROOT/'docs/MYC_RECOVERY_BATCH_TRANSFER_PROTOCOL.md'
FIT=RESULTS/'myc_response_memory_ljp006_fit.json.gz'


def propagate(driver,birth,step,initial_rna,initial_memory,k,beta,alpha):
    require(len(driver)==len(birth) and step>0 and k>0 and min(driver)>0 and min(birth)>=0
            and initial_memory>0 and initial_rna>0 and 0<=alpha<=beta,'Invalid conditional RNA integration')
    memory_step=exp(-step/(8*60));memory_mid=exp(-step/(16*60));rna_step=exp(-k*step)
    curve=[initial_rna];m=initial_memory
    for f,b in zip(driver,birth):
        mid=f+(m-f)*memory_mid
        effective=b*f**beta/mid**alpha
        curve.append(curve[-1]*rna_step+effective/k*(1-rna_step))
        m=f+(m-f)*memory_step
    return np.asarray(curve),m


def fit():
    require(sha(MYC)==MYC_SHA,'Benary fit changed')
    prior=read_json(MYC)['variants']['full'];pivot,w=prior['pivot_nM'],prior['weight']
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    document=libsbml.readSBMLFromString(xml);model=document.getModel()
    require(libsbml.formulaToL3String(model.getReaction('vTC100').getKineticLaw().getMath())==TRANSCRIPTION_LAW,'MYC law changed')
    require(model.getParameter('cycle_response_seconds').getValue()==28800.,'Slow time constant changed')
    k=model.getParameter('k2961').getValue()*60
    medium={g:{'E':1.56,'INS':861.}.get(g,0.) for g in LIGANDS}
    rhs=ConcentrationRHS(xml,medium);rates=kinase_targets(model)['MEK']
    capacity,induced,half,hill=[model.getParameter('k2820_'+str(i)).getValue() for i in range(1,5)]
    def activity(E):
        return 1-w+2*w*E/(pivot+E)
    def drivers(signal,step):
        middle=np.arange(step/2,1440,step)*60
        y=signal.sol(middle)
        scaled=(y[rhs.species.index('bCATENINnuc')]/half)**hill
        base=60*y[rhs.species.index('ag_MYC')]*(capacity+induced*scaled/(1+scaled))
        return activity(y[rhs.species.index('ppERK')]),base
    prep=solve(rhs,rhs.initial_state,[0,1440],1e-9,dense=True)
    signals={'prep':prep}
    for s,u in [('vehicle',1.),('drug',.1)]:
        for parameter,value in rates.values():
            rhs.roadrunner[parameter]=u*value
        signals[s]=solve(rhs,prep.y[:,-1],[0,180,1440],1e-9,dense=True)
    sources=[RESULTS/(n+'_prespecified_june3.json.gz') for n in ['selumetinib','pd0325901']]
    target=np.mean([[read_json(p)['scores']['observed']['MYC'][f'{h}:1.11'] for h in (3,24)] for p in sources],axis=0)
    initial_rna=rhs.initial_state[rhs.species.index('m_MYC')]
    initial_memory=activity(rhs.initial_state[rhs.species.index('ppERK')])
    def calculator(step):
        forces={s:drivers(v,step) for s,v in signals.items()}
        def predict(parameters):
            beta,frac=parameters;alpha=beta*frac
            prepared,m=propagate(*forces['prep'],step,initial_rna,initial_memory,k,beta,alpha)
            vals=[propagate(*forces[arm],step,prepared[-1],m,k,beta,alpha)[0][[round(180/step),round(1440/step)]] for arm in ('vehicle','drug')]
            return np.asarray([log2(drug/vehicle) for drug,vehicle in zip(vals[1],vals[0])])
        return predict
    coarse=calculator(1.)
    fine=calculator(.5)
    optimum=least_squares(lambda p:fine(p)-target,[2.,.65],bounds=([0.,0.],[8.,1.]),xtol=1e-10,ftol=1e-10,gtol=1e-10)
    require(optimum.success and np.max(abs(fine(optimum.x)-coarse(optimum.x)))<.005,'Conditional integration or fit failed')
    native=np.log2(signals['drug'].y[rhs.species.index('m_MYC'),1:]/signals['vehicle'].y[rhs.species.index('m_MYC'),1:])
    require(max(abs(fine([0.,0.])-native))<.001,'Reduced native MYC forecast diverges from actual cell')
    beta,frac=map(float,optimum.x)
    return dict(native_rna_half_minutes=log(2)/k,beta=beta,alpha=beta*frac,recovery_fraction=frac,pivot_nM=pivot,weight=w,memory_hours=8.,
                empirical_log2=target.tolist(),conditional_log2=fine(optimum.x).tolist(),coarse_log2=coarse(optimum.x).tolist(),
                native_log2=native.tolist(),source_sha256={p.name:sha(p) for p in [*sources,MYC,PLAN,Path(__file__)]})


if __name__=='__main__':
    save(FIT,fit())
