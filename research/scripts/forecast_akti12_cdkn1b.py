"""Test a defined acute RNA response to a second allosteric AKT inhibitor."""
import argparse
from hashlib import sha256
from math import log2
from pathlib import Path
from statistics import median

from forecast_cdkn1b_akt import DOSES,GENE_FIT,growth,model_xml
from score_flat90_transfer import RESULTS,ROOT,read_json,require,save,sha

PLAN=ROOT/'docs/AKTI12_CDKN1B_PULSE_TRANSFER_PLAN.md'
FIGURE=RESULTS/'akti12_parental_protein_source.json.gz'
FIT=RESULTS/'akti12_class_specific_dose_fit.json.gz'
PROJECTION=RESULTS/'akti12_cdkn1b_response_forecasts.json.gz'
FIG11='c8238cd31141660022d17e3fa4849089746448e971699eb5c0386568900f4e56'
FIG12='4387ab601f68cae5ee1f230c360fbf88ffacfb076aa3a928cd10f408cfbb431f'


def late_pulse(native_vehicle,native_drug,revised_vehicle_early,revised_drug_early,surviving):
    require(0<=surviving<=1 and min(*native_vehicle,*native_drug,revised_vehicle_early,revised_drug_early)>0,
            'Invalid pulse stocks')
    v=native_vehicle[1]+surviving*(revised_vehicle_early-native_vehicle[0])
    d=native_drug[1]+surviving*(revised_drug_early-native_drug[0])
    require(min(v,d)>0,'Pulse produces negative stock')
    return log2(d/v)


def review_figure(directory):
    from PIL import Image
    import numpy as np
    p=directory/'nihms137631f11.jpg'
    require(sha(p)==FIG11 and sha(directory/'nihms137631f12a.jpg')==FIG12,'Changed published perturbation images')
    raw=np.asarray(Image.open(p).convert('L'),dtype=float)
    require(raw.shape==(438,603),'Wrong image dimensions')
    def band(center,row,width,height,bg):
        area=raw[row-height:row+height+1,center-width:center+width+1]
        local=median(raw[bg,center-width:center+width+1].ravel())
        return float((local-area).mean())
    trials=[]
    for width in (6,8,10):
        for height in (1,2,3):
            for dy in (-1,0,1):
                lanes={}
                for arm,x in [('vehicle',149),('inhibitor_VIII',202)]:
                    lanes[arm]=[band(x,92+dy,width,height,[85,86,98,100]),
                                band(x,66+dy,width,height,[59,60,73,74])]
                p0,t0=lanes['vehicle'];p1,t1=lanes['inhibitor_VIII']
                require(min(p0,t0,t1)>0,'Unusable vehicle or total AKT band')
                trials.append(dict(half_width=width,half_height=height,shift=dy,lanes=lanes,remaining=(p1/t1)/(p0/t0)))
    ratios=[v['remaining'] for v in trials]
    return dict(original_sha256={'Fig11':FIG11,'Fig12':FIG12},source_paper_sha256=sha(directory/'AKTi12-primary.html'),
                band_LUT='603 by 438 native pixels, 8-bit grayscale, negative values retained',ROI=trials,
                image_summary=[min(ratios),median(ratios),max(ratios)],drug_uM=5.,hours=4.,
                source_interval=[.04,.26],primary_remaining=.15,plan_sha256=sha(PLAN))


def calibrate():
    import libsbml
    from scipy.optimize import brentq
    from fit_erk_rna_response import solve
    from forecast_accornero_akt import DUAL,source_ledger
    from forecast_alpelisib_class_i import PARENT
    source=read_json(FIGURE);xml=model_xml();rhs=growth(xml,1.)
    document=libsbml.readSBMLFromString(xml);ledger,_=source_ledger(document.getModel())
    initial=solve(rhs,rhs.initial_state,[0,1440],1e-8).y[:,-1]
    observed=source['source_interval'];target={'primary':source['primary_remaining'],'low_residual':observed[0],'high_residual':observed[1]}
    stock={}
    def amount(nm):
        if nm not in stock:
            state=initial.copy();state[rhs.species.index('AKTi')]+=nm
            y=solve(rhs,state,[0,240],1e-8).y[:,-1]
            stock[nm]=sum(y[rhs.species.index(s)]*ledger[s]['volume_liters'] for s in sorted(DUAL))
        return stock[nm]
    v=amount(0.);nominal=amount(5000.);fits={}
    for label,f in target.items():
        require(nominal/v<f<1,'Drug concentration cannot reproduce activity interval')
        n=brentq(lambda x:amount(x)/v-f,0,5000.,xtol=1e-4)
        fits[label]=dict(remaining=f,effective_nM_at_5uM=n,predicted=amount(n)/v)
    return dict(fits=fits,trial_relative={x:a/v for x,a in stock.items()},nominal_remaining=nominal/v,
                model_sha256=PARENT,source_sha256=sha(FIGURE),plan_sha256=sha(PLAN))


def projections():
    from fit_erk_rna_response import solve
    from math import exp,log
    fit=read_json(FIT);gain=read_json(GENE_FIT);arms={};ctrl={};signatures={}
    for variant,weight in [('native',None),('candidate',gain['weight'])]:
        xml=model_xml(weight);signatures[variant]=sha256(xml.encode()).hexdigest()
        rhs=growth(xml,.5);prepared=solve(rhs,rhs.initial_state,[0,1440],1e-9).y[:,-1];i=rhs.species.index('m_CDKN1B')
        ctrl[variant]=solve(rhs,prepared.copy(),[0,180,1440],1e-9).y[i,1:].tolist()
        arms[variant]={}
        for label,potency in fit['fits'].items():
            doses={}
            for dose in DOSES:
                state=prepared.copy();state[rhs.species.index('AKTi')]+=potency['effective_nM_at_5uM']*dose/5.
                values=solve(rhs,state,[0,180,1440],1e-9).y[i,1:].tolist()
                doses[dose]=dict(stock_nM=values,log2=[log2(a/b) for a,b in zip(values,ctrl[variant])])
            arms[variant][label]=doses
    rate=read_json(RESULTS/'flat90_turnover_bound_diagnostic.json.gz')['half_life_minutes']['CDKN1B']
    require(abs(rate-128.93362733629937)<1e-8,'Changed endogenous clearance')
    # Exactly carry over only the extra RNA at the switch. The registered half-life
    # and the 21-hour separation make this tiny even when early transcription is substantial.
    surviving=exp(-21*60*log(2)/rate)
    pulses={}
    for label in fit['fits']:
        pulses[label]={}
        for dose in DOSES:
            n=arms['native'][label][dose];c=arms['candidate'][label][dose]
            pulse=late_pulse(ctrl['native'],n['stock_nM'],ctrl['candidate'][0],c['stock_nM'][0],surviving)
            pulses[label][dose]=[c['log2'][0],pulse]
    return dict(arms=arms,pulse=pulses,vehicle_nM=ctrl,surviving=surviving,model_sha256=signatures,fit_sha256=sha(FIT),
                gene_fit_sha256=sha(GENE_FIT),plan_sha256=sha(PLAN),hours=[3,24])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('action',choices=('figure','fit','forecast'))
    cli.add_argument('--directory',type=Path);args=cli.parse_args()
    if args.action=='figure':
        save(FIGURE,review_figure(args.directory))
    elif args.action=='fit':
        save(FIT,calibrate())
    else:
        save(PROJECTION,projections())
