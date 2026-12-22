"""Freeze native RNA dynamics and plate-disjoint empirical PI3K-to-AKT RNA transfer."""
import argparse
from math import log2
from pathlib import Path
from statistics import median

from forecast_akti12_cdkn1b import FIT as AKTI12_FIT
from forecast_cdkn1b_akt import DOSES,DRUG_FIT,growth,model_xml
from score_flat90_transfer import RESULTS,ROOT,read_json,require,save,sha

PLAN=ROOT/'docs/AKT_INHIBITOR_BROAD_PANEL_TRANSFER_PLAN.md'
DESIGNS={'MK2206':RESULTS/'cdkn1b_mk2206_broad_design.json.gz','AKTi12':RESULTS/'akti12_broad_enrollment.json.gz'}
DONOR=RESULTS/'alpelisib_broad_held_score.json.gz'
ROSTER=RESULTS/'alpelisib_broad_design.json.gz'
OUTPUT=RESULTS/'akt_inhibitor_broad_rna_forecasts.json.gz'


def empirical_curves(donors,study,genes):
    disjoint={'MK2206':['alpelisib','buparlisib'],'AKTi12':['GDC-0941']}[study]
    curves={}
    for label,drugs in [('all',list(donors)),('disjoint',disjoint)]:
        for alignment in ('nominal','near'):
            gene_curves={}
            for g in genes:
                predictions={}
                for key in donors[drugs[0]][g]:
                    reference=key if alignment=='nominal' else key.split(':')[0]+':1.11'
                    predictions[key]=median(donors[d][g][reference] for d in drugs)
                gene_curves[g]=predictions
            curves[label+'_'+alignment]=gene_curves
    return curves


def forecast():
    from fit_erk_rna_response import solve
    from forecast_alpelisib_class_i import PARENT
    from hashlib import sha256
    design=read_json(ROSTER);genes=sorted(design['gene_to_entrez']);panels=design['panels'].copy()
    panels.update(previously_unopened=[g for g in panels['native'] if g!='CDKN1B'],RHEB=['RHEB'],CDKN1B_known=['CDKN1B'])
    require(len(genes)==30 and len(panels['previously_unopened'])==28,'Incorrect new endpoint family')
    doses={'MK2206':read_json(DRUG_FIT)['estimates']['released']['accessible_nM']/10.,
           'AKTi12':read_json(AKTI12_FIT)['fits']['primary']['effective_nM_at_5uM']/5.}
    xml=model_xml();rhs=growth(xml,.5);idx=[rhs.species.index('m_'+g) for g in genes]
    require(sha256(xml.encode()).hexdigest()==PARENT,'Different native full-cell model')
    grades={}
    for grade,tol in [('standard',1e-8),('tight',1e-9)]:
        prep=solve(rhs,rhs.initial_state,[0,1440],tol).y[:,-1]
        vehicle=solve(rhs,prep.copy(),[0,180,1440],tol).y[idx,1:]
        by_drug={}
        for study,activity in doses.items():
            dynamic={g:{} for g in genes}
            for dose in DOSES:
                state=prep.copy();state[rhs.species.index('AKTi')]+=dose*activity
                stocks=solve(rhs,state,[0,180,1440],tol).y[idx,1:]
                for g,values,control in zip(genes,stocks,vehicle):
                    for hour,value,base in zip((3,24),values,control):
                        require(min(value,base)>0,'Invalid RNA concentration')
                        dynamic[g][f'{hour}:{dose}']=log2(value/base)
            by_drug[study]=dynamic
        grades[grade]=by_drug
    delta=max(abs(value-grades['standard'][s][g][key]) for s,v in grades['tight'].items() for g,rows in v.items()
              for key,value in rows.items())
    require(delta<1e-5,'Unstable drug panel forecasts')
    donor=read_json(DONOR)['observed'];pred={}
    for study,forecasted in grades['tight'].items():
        pred[study]=dict(native=forecasted,**empirical_curves(donor,study,genes))
        pred[study]['constant']={g:{k:0. for k in forecasted[g]} for g in genes}
    return dict(predictions=pred,max_native_solver_delta=delta,grade_native=grades,model_sha256=PARENT,panels=panels,
                gene_to_entrez=design['gene_to_entrez'],primary_dose_uM={'MK2206':10.,'AKTi12':3.33},
                pharmacodynamic_sources={p.name:sha(p) for p in (DRUG_FIT,AKTI12_FIT)},donor_sha256=sha(DONOR),
                dose_nM_per_uM=doses,recipient_design_sha256={g:sha(p) for g,p in DESIGNS.items()},
                plan_sha256=sha(PLAN),runner_sha256=sha(Path(__file__)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    save(OUTPUT,forecast())
