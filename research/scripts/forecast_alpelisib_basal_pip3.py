"""Determine which two-source PIP3 inhibitions can satisfy independent lipid and AKT constraints."""
import argparse
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean

from forecast_alpelisib_class_i import FIT,PARENT,activity_at_dose
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha

PLAN=ROOT/'docs/ALPELISIB_BASAL_PIP3_FEASIBILITY_PLAN.md'
FORECAST=RESULTS/'alpelisib_basal_two_source_forecast.json.gz'


def residual(dose,anchor):
    require(isfinite(dose) and dose>=0 and isfinite(anchor) and 0<=anchor<=1,'Invalid source fraction or dose')
    if dose==0:return 1.
    if anchor==0:return 0.
    return activity_at_dose(dose,anchor)


def arm_ratios(vehicle,exposed):
    from math import isfinite
    require(all(isfinite(v) and v>=0 for v in [*vehicle.values(),*exposed.values()]) and
            vehicle['EGF']>vehicle['mock']>0,'Poorly resolved positive vehicle stimulus')
    return dict(mock_ratio=exposed['mock']/vehicle['mock'],EGF_ratio=exposed['EGF']/vehicle['EGF'],
                stimulus_excess=(exposed['EGF']-exposed['mock'])/(vehicle['EGF']-vehicle['mock']))


def forecast():
    import libsbml
    from scipy.optimize import brentq
    from forecast_cdkn1b_akt import model_xml,growth
    from forecast_class_i_a66 import build_context,forecast as starved
    from forecast_accornero_akt import DUAL,AMBIGUOUS,source_ledger
    from fit_erk_rna_response import solve
    calibration=read_json(FIT);desired=calibration['fitted_ratio']
    require(abs(desired-.34091136748617806)<1e-9,'Unexpected lipid target')
    xml=model_xml();require(sha256(xml.encode()).hexdigest()==PARENT,'Changed intact cell')
    doc=libsbml.readSBMLFromString(xml);model=doc.getModel();basal=model.getReaction('vP183')
    require(libsbml.formulaToL3String(basal.getKineticLaw().getMath())=='k1811 * PIP2 * Cytoplasm' and
            basal.getNumReactants()==basal.getNumProducts()==1 and basal.getReactant(0).getSpecies()=='PIP2'
            and basal.getProduct(0).getSpecies()=='PIP3','Wrong basal PIP3 route')
    base=model.getParameter('k1811').getValue();ledger,_=source_ledger(model)
    tol=1e-8;context=build_context(tol);withdrawn=context[0]
    growing=growth(xml,.5);ready=solve(growing,growing.initial_state,[0,1440],tol).y[:,-1]
    def growth_stocks(r,b):
        for rate,v in context[2].values():growing.roadrunner[rate]=r*v
        growing.roadrunner['k1811']=b*base
        state=solve(growing,ready.copy(),[0,60],tol).y[:,-1]
        return {name:sum(state[growing.species.index(s)]*ledger[s]['volume_liters'] for s in sorted(group))
                for name,group in [('certain',DUAL),('mono',AMBIGUOUS)]}
    vehicle_growth=growth_stocks(1.,1.)
    def growth_ratios(r,b,dose):
        x=growth_stocks(residual(dose,r),residual(dose,b))
        return dict(certain=x['certain']/vehicle_growth['certain'],
                    include_mono=(x['certain']+x['mono'])/(vehicle_growth['certain']+vehicle_growth['mono']))
    trial={}
    def signals(r,b):
        key=r,b
        if key not in trial:
            withdrawn.roadrunner['k1811']=b*base
            output=starved(context,r,tol,[0,1])
            trial[key]={signal:{arm:record[signal][-1] for arm,record in output.items()}
                        for signal in ('PIP3_total_nmol','ppAKT_nmol')}
        return trial[key]
    control=signals(1.,1.);iso={};domain=[]
    def profile(b):
        if b in iso:return iso[b]
        def error(r):
            return arm_ratios(control['PIP3_total_nmol'],signals(r,b)['PIP3_total_nmol'])['stimulus_excess']-desired
        endpoints=[error(0.),error(1.)]
        if endpoints[0]*endpoints[1]>0:
            iso[b]=None;domain.append(dict(basal=b,endpoint_residuals=endpoints));return None
        r=brentq(error,0.,1.,xtol=1e-7)
        value=signals(r,b)
        iso[b]=dict(basal=b,receptor=r,starved={s:arm_ratios(control[s],a) for s,a in value.items()},
                    starved_amounts=value,growing_1p11=growth_ratios(r,b,1.11))
        return iso[b]
    presampled=[profile(b) for b in (0.,.25,.5,.75,1.)]
    presampled=[p for p in presampled if p]
    require(len(presampled)>=2,'Lipid target has no resolved admissible interval')
    def find_target(y):
        for a,b in zip(presampled,presampled[1:]):
            if (a['growing_1p11']['certain']-y)*(b['growing_1p11']['certain']-y)<=0:
                v=brentq(lambda b:profile(b)['growing_1p11']['certain']-y,a['basal'],b['basal'],xtol=1e-6)
                return dict(attainable=True,row=profile(v))
        return dict(attainable=False,row=min(presampled,key=lambda p:abs(p['growing_1p11']['certain']-y)))
    selected={label:find_target(y) for label,y in [('midpoint',.08),('lower',.04),('upper',.12)]}
    primary=selected['midpoint']['row'];native=profile(1.)
    extras={label:{str(d):growth_ratios(p['receptor'],p['basal'],d) for d in (.04,.12,.37,1.11)}
            for label,p in [('receptor_only',native),('joint',primary)]}
    donor=calibration['donor']['experiments'];measured=[r['B-0']['molecular_sum']/r['D-0']['molecular_sum'] for r in donor]
    pooled=mean(r['B-0']['molecular_sum'] for r in donor)/mean(r['D-0']['molecular_sum'] for r in donor)
    require(abs(native['receptor']-calibration['fraction'])<1e-5,'Two-source native boundary changed prior fit')
    return dict(parent_sha256=PARENT,baseline_rate_parameter=['k1811',base],class_I_reactions=context[2],
                plan_sha256=sha(PLAN),lipid_fit_sha256=sha(FIT),held_workbook_sha256='61972f3f5a88ee4ad9e155d63d92d5788c0665ee560c20f8a9df72e824ccafc3',
                observed_basal_lipid=dict(individual=measured,pooled=pooled),target_lipid_excess=desired,
                source_dose_sensitivity=extras,selected=selected,admissible=[p for p in iso.values() if p],excluded=domain,
                source_pip3_and_s473_vehicle=control,solver_rtol=tol,runner_sha256=sha(Path(__file__)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.parse_args();save(FORECAST,forecast())
