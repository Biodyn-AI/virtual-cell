"""Assess the independent CDK and MYC promoter models in the original physical LINCS wells."""
import argparse
from pathlib import Path

from review_lincs_level3 import observations,summarize_panel
from score_flat90_transfer import RESULTS,read_json,require,save,sha

PALBO=RESULTS/'palbociclib_lincs_external_freeze.json.gz'
MYC=RESULTS/'myc_erk_synthesis_external_seal.json.gz'
PALBO_SHA='59c97a26070f5072ae107d46ccaa671a08f7448eda8122af7c65ab11d3dceabe'
MYC_SHA='4803ce356f33400f43cdd3df417d88187b4a772085d08de51de101c2a9f9be34'


def evaluate(design,measurements,curves,panels,expected_plates):
    observed,counts=observations(design,measurements,set())
    for key,used in counts.items():
        hour=int(key.split(':')[0])
        expected=expected_plates if isinstance(expected_plates,int) else expected_plates[hour]
        require(len(used)==expected,'Incorrect number of independent plates')
    clocks=[(h,d) for h in design['hours'] for d in design['doses_uM']]
    windows={'all':clocks,**{f'{h}h':[(t,d) for t,d in clocks if t==h] for h in design['hours']},
             **{f'{h}h_{d:g}uM':[(h,d)] for h,d in clocks}}
    scores={w:{p:summarize_panel(observed,curves,roster,times) for p,roster in panels.items()} for w,times in windows.items()}
    per_plate={}
    for plate,r in design['plates'].items():
        h=r['hours']
        if plate not in counts[f"{h}:{design['doses_uM'][0]}"]:
            continue
        singles,_=observations(dict(design,hours=[h],plates={plate:r}),measurements,set())
        per_plate[plate]={w:{p:summarize_panel(singles,curves,roster,times) for p,roster in panels.items()}
                          for w,times in windows.items() if w.startswith(f'{h}h')}
    return dict(windows=scores,coverage=counts,plates=per_plate,observed={g:{f'{h}:{d}':v for (h,d),v in obs.items()} for g,obs in observed.items()})


def myc_forecasts(design,seal,drug,reporter):
    forecasts={}
    for h in design['hours']:
        t=design['minutes'].index(h*60)
        forecasts[str(h)]={}
        for d in design['doses_uM']:
            primary=str(seal['primary_residual'])
            candidates={'constant':0.,'native':design['by_activity'][primary]['rna_log2_vs_vehicle']['MYC'][t]}
            for model,trial in seal['variants'].items():
                grid=trial['lincs']['log2_vs_control']
                candidates[model]=grid[primary]['m_MYC'][t]
                for activity,row in grid.items():
                    candidates[f'{model}_activity_{activity}']=row['m_MYC'][t]
                if drug=='PD0325901':
                    residual=str(reporter['mapping'][reporter['primary']][str(d)]['residual'])
                    candidates[model+'_reporter']=grid[residual]['m_MYC'][t]
            forecasts[str(h)][str(d)]={'log2_vs_untreated':{'MYC':candidates}}
    return forecasts


def score(drug,source,level):
    require(sha(MYC)==MYC_SHA and sha(PALBO)==PALBO_SHA,'Changed perturbation forecast')
    measured=read_json(source)
    if level=='june3':
        expected=PALBO_SHA if drug=='palbociclib' else MYC_SHA
        key='forecast_sha256' if drug=='palbociclib' else 'additional_myc_forecast_sha256'
        require(measured['sources'][key]==expected and measured['sources']['treatment']==drug,'Incorrect measured cohort or seal')
    if drug=='palbociclib':
        design=read_json(PALBO)
        forecasts={h:{d:{'log2_vs_untreated':v} for d,v in by_dose.items()} for h,by_dose in design['forecasts'].items()}
        panels={'all':design['native_genes'],'persistent':design['persistent'],'MYC':['MYC']}
    else:
        seal=read_json(MYC)
        path=RESULTS/'lincs_mek_kinase_forecast_tight.json.gz'
        ktr=RESULTS/'lincs_pd0325901_ktr_conditional.json.gz'
        require(sha(path)==seal['kinase_forecast_sha256'] and sha(ktr)==seal['reporter_sha256'],'Wrong kinase or reporter model')
        design=read_json(path);design['plates']=design['plates'][drug]
        forecasts=myc_forecasts(design,seal,drug,read_json(ktr))
        panels={'MYC':['MYC']}
    # Later release retained five physical plates, with fewer DMSO wells on individual plates.
    nplates={3:2,24:3} if level=='later3' else 3
    expected={w for p in design['plates'].values() for w in [*p['DMSO'],*p['drug'].values()]}
    for roster in measured['genes'].values():
        if level=='later3':
            require(set(roster)<=expected,'Unexpected physical wells in 2020 release')
        else:
            require(set(roster)==expected,'Missing or unexpected physical well')
    return dict(drug=drug,level=level,source_sha256=sha(source),forecasts_sha256=PALBO_SHA if drug=='palbociclib' else MYC_SHA,
                scorer_sha256=sha(Path(__file__)),scores=evaluate(design,measured['genes'],forecasts,panels,nplates))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('drug',choices=['palbociclib','selumetinib','PD0325901']);cli.add_argument('source',type=Path)
    cli.add_argument('--level',choices=['june3','raw2','later3'],required=True)
    args=cli.parse_args()
    save(RESULTS/f'{args.drug.lower()}_prespecified_{args.level}.json.gz',score(args.drug,args.source,args.level))
