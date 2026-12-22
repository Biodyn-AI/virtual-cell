"""Transfer a 1 µM alpelisib lipid calibration to independently collected parental MCF10A RNA."""
import argparse
from hashlib import sha256
from math import isfinite,log2
from pathlib import Path
from statistics import mean

from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha

FIT=RESULTS/'alpelisib_class_i_lipid_fit.json.gz'
PLAN=ROOT/'docs/ALPELISIB_CLASS_I_TRANSFER_PLAN.md'
PARENT='84f4dbff7108e536a7533016a9db8369a673fc3b218a394f72f9fb915a1ed216'
FOXO='cbe28e89b088b9f4d8db611ea90ff7e4bba00f8f6267c906e1548b16ba8dc3c2'
DOSES=(.04,.12,.37,1.,1.11,3.33,10.)


def activity_at_dose(dose,anchor):
    require(isfinite(dose) and dose>=0 and 0<anchor<=1,'Invalid dose or one-micromolar activity')
    return 1/(1+dose*(1/anchor-1))


def washed_state(species,prepared):
    from vhcell.signaling import LIGANDS
    state=prepared.copy()
    for g in LIGANDS:
        state[species.index(g)]=0.
    return state


def lipid_donor(directory):
    from fit_pip3_a66_transfer import SOURCE_NAME,SOURCE_SHA,workbook_cells
    from forecast_class_i_a66 import stimulus_excess_ratio
    composition=directory/SOURCE_NAME
    dose_book=directory/'Quantification - 24th experiment.xlsx'
    require(sha(composition)==SOURCE_SHA and sha(dose_book)=='61972f3f5a88ee4ad9e155d63d92d5788c0665ee560c20f8a9df72e824ccafc3','New lipid inputs')
    exposure=workbook_cells(dose_book,'AKT308-473')
    for row,condition in [(9,'Mock'),(10,'Mock'),(11,'Mock'),(18,'EGF'),(19,'EGF'),(20,'EGF')]:
        label=' '.join(exposure['A'+str(row)].split())
        require(label==f'1μΜ BYL719 - {condition} 1min','Unexpected donor exposure or time')
    cells=workbook_cells(composition,'PIP3')
    experiments=[]
    for columns,name in [('ABCDEFG','23rd experiment'),('IJKLMNO','24th experiment')]:
        require(cells[columns[0]+'1']==name and [cells[k+'3'] for k in columns]==
                ['Sample','C36:2','C36:1','C38:4','C38:3','C38:2','Total'],'Unexpected donor species roster')
        quantities={}
        for r,arm in ((4,'D-0'),(6,'B-0'),(7,'D-1'),(9,'B-1')):
            require(cells[columns[0]+str(r)]==arm,'Unexpected dose or physical lipid sample')
            quantities[arm]=dict(molecular_sum=sum(cells[c+str(r)] for c in columns[1:-1]),total=cells[columns[-1]+str(r)])
        experiments.append(quantities)
    def remaining(row):
        return stimulus_excess_ratio(row['D-1'],row['D-0'],row['B-1'],row['B-0'])
    ratios={}
    for field in ('molecular_sum','total'):
        quantities=[{k:v[field] for k,v in e.items()} for e in experiments]
        averages={a:mean(e[a] for e in quantities) for a in quantities[0]}
        ratios[field]=dict(pooled=remaining(averages),individual=[remaining(e) for e in quantities],arm_means=averages)
    return dict(experiments=experiments,ratios=ratios,dose_uM=1.,source_sha256={p.name:sha(p) for p in (composition,dose_book)})


def calibrate(directory):
    from scipy.optimize import brentq
    from forecast_class_i_a66 import build_context,forecast,stimulus_excess_ratio
    donor=lipid_donor(directory);observed=donor['ratios']['molecular_sum']['pooled']
    context=build_context(1e-9)
    def measure(fraction):
        arms=forecast(context,fraction,1e-9,[0,1])
        return {k:v['PIP3_total_nmol'][-1] for k,v in arms.items()}
    vehicle=measure(1.);trials={}
    def ratio(f):
        if f not in trials:
            v=measure(f)
            trials[f]=stimulus_excess_ratio(vehicle['EGF'],vehicle['mock'],v['EGF'],v['mock'])
        return trials[f]
    require(ratio(0.)<observed<ratio(1.),'Non-bracketed lipid residual')
    fit=brentq(lambda f:ratio(f)-observed,0.,1.,xtol=2e-9)
    require(abs(ratio(fit)-observed)<1e-6,'Lipid root failed')
    return dict(fraction=fit,donor=donor,fitted_ratio=ratio(fit),trials=trials,
                plan_sha256=sha(PLAN),parent_sha256=context[-1])


def forecast_recipient(recipient,variant,grade):
    import libsbml
    from fit_erk_rna_response import background,solve
    from fit_foxo_class_i_targets import apply_foxo_targets
    from forecast_benary_single_cell import kinase_targets
    from forecast_class_i_a66 import class_i_targets
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS
    row=read_json(FIT)
    a66=read_json(RESULTS/'class_i_pi3k_a66_lipid_fit.json.gz')['fraction']
    require(abs(a66-.3572258164563463)<1e-12,'Different independent A66 donor')
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    if variant=='foxo':
        xml=apply_foxo_targets(xml,read_json(RESULTS/'smit_foxo_rna_coefficients.json.gz'))
    digest=sha256(xml.encode()).hexdigest()
    require(digest==(FOXO if variant=='foxo' else PARENT),'Unexpected full-cell equations')
    model=libsbml.readSBMLFromString(xml)
    rates=class_i_targets(kinase_targets(model.getModel())['PI3K'])
    broad=recipient=='Broad'
    genes=(list(read_json(RESULTS/'lincs_mek_kinase_forecast_tight.json.gz')['gene_to_entrez']) if broad else
           [*read_json(RESULTS/'flat90_gupta_stock_freeze.json')['target_ids'],'MYC','DUSP6'])
    scales={'half':.5} if broad else {'full':1.,'half':.5}
    clocks=[0,60,180,1440] if broad else [0,240]
    activity={'vehicle':1.,'one_uM_anchor':row['fraction'],'A66_anchor':a66}
    if broad:
        activity.update({f'dose_{d:g}':activity_at_dose(d,row['fraction']) for d in DOSES if d!=1.})
        activity['complete_block']=0.
    tol=1e-9 if grade=='tight' else 1e-8
    scenarios={}
    for label,scale in scales.items():
        ligands={x:{'E':3.12*scale,'INS':1722.*scale}.get(x,0.) for x in LIGANDS}
        rhs=ConcentrationRHS(xml,ligands);idx=[rhs.species.index('m_'+g) for g in genes]
        state=solve(rhs,rhs.initial_state,[0,1440],tol).y[:,-1]
        if not broad:
            state=washed_state(rhs.species,state)
        curves={};signals={}
        for arm,fraction in activity.items():
            for rate,base in rates.values():
                rhs.roadrunner[rate]=base*fraction
            states=solve(rhs,state.copy(),clocks,tol).y
            stocks=states[idx]
            require(stocks.min()>0,'Invalid recipient RNA stock')
            if arm=='vehicle':
                control=stocks
            curves[arm]={g:[log2(a/b) for a,b in zip(values,reference)] for g,values,reference in zip(genes,stocks,control)}
            signals[arm]={s:states[rhs.species.index(s)].tolist() for s in ('PIP3','ppAKT','FOXOnuc','ppERK')}
        scenarios[label]=dict(log2_vs_vehicle=curves,signals_nM=signals)
    return dict(recipient=recipient,variant=variant,grade=grade,minutes=clocks,medium_before_exposure=scales,
        class_i_rates=rates,activity=activity,scenarios=scenarios,model_sha256=digest,fit_sha256=sha(FIT),plan_sha256=sha(PLAN))


def forecast_path(study,arm,grade):
    return RESULTS/f'alpelisib_{study.lower()}_{arm}_{grade}.json.gz'


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['fit','Broad','MSK']);cli.add_argument('--donor',type=Path)
    cli.add_argument('--variant',choices=['native','foxo'],default='native')
    cli.add_argument('--grade',choices=['tight','standard'],default='tight')
    args=cli.parse_args()
    if args.action=='fit':
        save(FIT,calibrate(args.donor))
    else:
        save(forecast_path(args.action,args.variant,args.grade),forecast_recipient(args.action,args.variant,args.grade))
