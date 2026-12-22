"""Transfer frozen mechanistic and size-only clocks to human single-cell assayed division times."""
import argparse
from pathlib import Path

import numpy as np

from competitive_cycle import checked
from hms48_source import digest
from lineage_clock import load,save
from size_division_transfer import ginzberg,early_inputs


def empirical(rank,mass,donor_rank,donor_mass,y):
    k=max(3,int(np.ceil(.2*len(y))))
    local=np.array([np.median(y[np.argsort(abs(donor_rank-r))[:k]]) for r in rank])
    intercept,slope=np.polynomial.polynomial.polyfit(np.log(donor_mass),y,1)
    rank_intercept,rank_slope=np.polynomial.polynomial.polyfit(donor_rank,y,1)
    return {'median':np.full(len(rank),np.median(y)), 'log_size':intercept+slope*np.log(mass),
            'rank_linear':rank_intercept+rank_slope*rank,'neighbors':local}


def forecasts(training,rank):
    rank=np.asarray(rank)
    dr,dg,dd,dm=[np.array(training[k]) for k in ('rank','g1','division','relative_mass')]
    mass=np.quantile(dm,rank)
    post=training['median_post_g1']
    g1=empirical(rank,mass,dr,dm,np.minimum(dg,30.))
    mitosis={m+'_direct':v for m,v in empirical(rank,mass,dr,dm,dd).items()}
    for name,model in training['clocks'].items():
        curve=np.interp(mass,model['size_grid'],model['g1_hours'])
        center=model['ref']
        if name=='heldt':
            g1['heldt_published']=np.full(len(rank),center)
            g1['heldt_raw_dilution']=curve
        g1[name+'_dilution']=np.median(dg)+curve-center
        g1[name+'_donor_gain']=model['intercept']+model['gain']*(curve-center)
    g1={m:np.clip(v,0.,30.) for m,v in g1.items()}
    mitosis.update({m:v+post for m,v in g1.items()})
    return {'g1':g1, 'mitosis':mitosis}


def score_endpoint(target,curves):
    keep=np.isfinite(target)
    if not keep.any():
        return {'n':0,'mae':{}}
    return {'n':int(sum(keep)),'observed_median':float(np.median(target[keep])),
            'mae':{m:float(np.mean(abs(curve[keep]-target[keep]))) for m,curve in curves.items()},
            'bias':{m:float(np.mean(curve[keep]-target[keep])) for m,curve in curves.items()}}


def evaluate_batch(rank,g1,division,training,local=None):
    curves=forecasts(training,rank)
    targets={'g1':np.minimum(g1,30.),'mitosis':division}
    aggregate={e:score_endpoint(y,curves[e]) for e,y in targets.items()}
    if local is not None:
        local_rank,local_g1,local_m=local
        calibration=forecasts(training,local_rank)
        for e,target in targets.items():
            y=local_g1 if e=='g1' else local_m
            if e=='g1':
                y=np.minimum(y,30.)
            ok=np.isfinite(y)
            donor_mass=np.array(training['relative_mass'])
            extra=empirical(rank,np.quantile(donor_mass,rank),local_rank[ok],np.quantile(donor_mass,local_rank[ok]),y[ok])
            adjusted={m:np.clip(v+np.median(y[ok]-calibration[e][m][ok]),0.,30. if e=='g1' else np.inf)
                      for m,v in curves[e].items()}
            for method,v in extra.items():
                adjusted['local_'+method]=np.clip(v,0,30. if e=='g1' else np.inf)
                equivalent=method if e=='g1' else method+'_direct'
                adjusted['half_local_'+method]=np.clip((v+curves[e][equivalent])/2,0,30. if e=='g1' else np.inf)
            aggregate[e+'_calibrated']=score_endpoint(target,adjusted)
    return aggregate


def ginzberg_batches(raw,line):
    for batch,rows,interval in ginzberg(checked(raw,'ginzberg-fig4.zip'),line):
        gem=np.asarray(rows['GemRise'],float)
        entry=np.asarray(rows['Mentry'],float)
        prefix=early_inputs(rows['Area'],gem,interval,0)
        valid=np.isfinite(prefix[:,0])
        clock=5*interval/60.
        g1=(gem-1)*interval/60.
        mitosis=(entry-1)*interval/60.
        # The size measurement ends after birth; restrict scored events to those still prospective at that time.
        g1[g1<=clock]=np.nan
        mitosis[mitosis<=clock]=np.nan
        yield str(batch),(prefix[valid,0],g1[valid],mitosis[valid])


def score(raw,frozen):
    studies={}
    for line in ['RPE','HeLa']:
        first,*later=list(ginzberg_batches(raw,line))
        cohorts={}
        for lab,(rank,g1,mitosis) in later:
            cohorts[lab]=evaluate_batch(rank,g1,mitosis,frozen['lines'][line],first[1])
        studies[line]=cohorts
    return {'Ginzberg':studies}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('raw','frozen','output'):
        cli.add_argument(k,type=Path)
    a=cli.parse_args()
    if digest(a.frozen)!='d4c9062b921a2e3251d853549690c65d69720565a5f8d20bcdf77f5dd8b26468':
        cli.error('Expected original frozen candidate clocks')
    result=score(a.raw,load(a.frozen))
    result['frozen_sha256']=digest(a.frozen)
    save(a.output,result)
