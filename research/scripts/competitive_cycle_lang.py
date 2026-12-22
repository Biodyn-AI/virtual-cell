"""Reproduce 16 observables in Lang's full-cycle RPE1 model and transfer its unaltered period."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from competitive_cycle import checked
from competitive_cycle_early_growth import duration, inputs, wells
from competitive_cycle_score import ginzberg_batches
from hms48_source import digest
from lineage_clock import load, save
from phase_clock_transfer import chao_cycles, liu_cycles


FILES = {'competitive_cycle_lang.sbml':'b21188ce5ccb0f2537446e6b3e2f3ada6d6653ba7d14a116aba597017ae1dbf0',
         'competitive_cycle_lang_measurements.tsv':'ff01c445d7fbd1a37c75e1f088933124bd37ac6f8ad08b8ed712dee30f9c3940',
         'competitive_cycle_lang_observables.tsv':'ef43bfcf90f5aebc5df9a1341c8eee027c5b089aad15566cb07594aec73f6ee5',
         'competitive_cycle_lang_parameters.tsv':'eb70d5050700ee675f0936f1253aebae82cd1bf9ddc773e5fbfefe1b14bd75c0'}


def observable(formula, params, species):
    # Source formulas are each a published offset plus a scale times a sum of amounts.
    intercept, remaining=formula.split(' + ',1)
    gain, terms=remaining.split(' * ',1)
    return params[intercept]+params[gain]*sum(species[key.strip()] for key in terms.strip('() ').split('+'))


def tsv(raw, suffix):
    with (raw/('competitive_cycle_lang_'+suffix+'.tsv')).open() as src:
        return list(csv.DictReader(src,delimiter='\t'))


def reference(raw):
    import roadrunner
    for name,sha in FILES.items():
        if digest(raw/name)!=sha:
            raise ValueError(f'Changed Lang source {name}')
    simulator=roadrunner.RoadRunner(str(raw/'competitive_cycle_lang.sbml'))
    simulator.integrator.relative_tolerance=1e-8
    cols=['time','aCCNB','tCCNB']+list(simulator.model.getFloatingSpeciesIds())
    # One minute per output among 96 hours. SBML time is seconds, species are amounts.
    values=np.asarray(simulator.simulate(0,96*3600,96*60+1,cols))
    trajectories=dict(zip(cols,values.T))
    cycles={}
    for k in ('aCCNB','tCCNB'):
        signal=trajectories[k]
        peaks=find_peaks(signal,prominence=.1*np.ptp(signal),distance=10*60)[0]
        if len(peaks)<4:
            raise ValueError('The published cycle failed to oscillate')
        hours=trajectories['time'][peaks]/3600.
        cycles[k]={'peaks_h':hours.tolist(),'period_h':float(np.median(np.diff(hours)))}
    params={k['parameterId']:float(k['nominalValue']) for k in tsv(raw,'parameters')}
    measurements=tsv(raw,'measurements')
    fits={}
    for obs in tsv(raw,'observables'):
        name=obs['observableId']
        rows=[r for r in measurements if r['observableId']==name]
        target=np.array([float(r['measurement']) for r in rows])
        pred=observable(obs['observableFormula'],params,trajectories)
        aligned=np.interp([float(r['time']) for r in rows],trajectories['time'],pred)
        rmse=float(np.mean((target-aligned)**2)**.5)
        fits[name]={'n':len(rows),'pearson_r':float(np.corrcoef(target,aligned)[0,1]),'rmse':rmse,
                    'relative_rmse_vs_mean':rmse/float(np.std(target))}
    return {'cycles':cycles,'pseudotime_hours_used_by_authors':19.,'source_fit':fits,'sha256':FILES}


def errors(obs, fixed):
    y=np.asarray(obs)
    y=y[np.isfinite(y)]
    return {'n':len(y),'median_h':float(np.median(y)),'mae':{k:float(np.mean(abs(y-v))) for k,v in fixed.items()}}


def benchmark(raw,refs):
    model=reference(raw)
    lang=model['cycles']['aCCNB']['period_h']
    source=load(refs/'competitive_cycle_frozen.json.gz')
    chao=chao_cycles(checked(raw,'chao-fig1.xlsx'))
    constants={'Lang':lang,'source_19h':19.,'calendar_24h':24.,'Chao_RPE':float(np.median(chao.sum(axis=1)))}
    comparisons={'Chao_RPE':errors(chao.sum(axis=1),{k:v for k,v in constants.items() if k!='Chao_RPE'})}
    for line,_,stages,_ in liu_cycles(checked(raw,'liu-fig3.mat')):
        comparisons['Liu_'+line]=errors(stages.sum(axis=1),constants)
        line_source=source['lines'][line]
        fixed={**constants,'Liu_line_median':float(np.median(line_source['division']))}
        fixed['Heldt_plus_Liu_postG1']=source['reference']['transitions_hours']['0.01']+line_source['median_post_g1']
        for batch,(_,g1,mitosis) in list(ginzberg_batches(raw,line))[1:]:
            comparisons['Ginzberg_'+line+'_'+batch]={'mitosis':errors(mitosis,fixed),'g1':errors(np.minimum(g1,30.),
                {'six_hours':6.,'Chao_RPE':float(np.median(chao[:,0])),'Heldt':source['reference']['transitions_hours']['0.01']})}
    for name,well in wells(raw).items():
        if name=='DMSO_C7':
            continue
        ids,_=inputs(well)
        data=duration(well,ids)
        keep=np.isfinite(data).all(axis=1)&(data[:,0]>3.)&(data[:,1]>data[:,0])
        comparisons['eLife_'+name]=errors(data[keep,1],constants)
    return {'reference':model,'published_period_transfer':comparisons}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('raw','reference','output'):
        parser.add_argument(arg,type=Path)
    a=parser.parse_args()
    save(a.output,benchmark(a.raw,a.reference))
