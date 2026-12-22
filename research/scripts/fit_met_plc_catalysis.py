"""Estimate only the common catalytic activity of the two MET–PLC complexes from Gross phospho-ERK."""
import argparse
from hashlib import sha256
from pathlib import Path

from scipy.optimize import brentq
from audit_met_parallel_routes import context,LIGANDS,PLAN,set_activities
from fit_erk_rna_response import background
from fit_hgf_signal_availability import trajectory
from fit_met_ras_catalysis import install
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha
from vhcell.rna_regulation_profiles import build_research_profile

OUTPUT=RESULTS/'met_plc_gross_calibration.json.gz'
HGF_FIT=RESULTS/'hgf_erk_availability_fit.json.gz'


def model_xml(fit):
    parent,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    require(sha256(parent.encode()).hexdigest()==fit['parent_sha256'],'Parent experimental cell changed')
    return install(parent,fit['kinetic_rates'],fit['fraction'])


def estimate(export):
    ctx=context(1e-9)
    source=read_json(HGF_FIT)
    require(ctx['model_sha']==source['sbml_sha256'],'Different Gross calibration cell')
    target=source['relative_stimulated_excess'];samples={}
    def empirical_residual(f):
        if f not in samples:
            set_activities(ctx,('met_plc',),f)
            concentrations={}
            for a,(l,d) in LIGANDS.items():
                state=trajectory(ctx['rhs'],ctx['prepared'],l,d,[0,60],1e-9)[:,-1]
                concentrations[a]=float(ctx['pools']['ppERK']@state)
            control,egf,hgf=(concentrations[a] for a in ('vehicle','EGF','HGF'))
            require(egf>control,'Unusable EGF reference')
            samples[f]=dict(pERK_nmol=concentrations,relative_excess=(hgf-control)/(egf-control))
        return samples[f]['relative_excess']-target
    grid=(0.,.1,.25,.5,.75,1.)
    residuals=[empirical_residual(f) for f in grid]
    require(all(a<b for a,b in zip(residuals,residuals[1:])) and residuals[0]<0<residuals[-1],
            'PLC-only donor cannot bracket a monotone solution')
    solution=brentq(empirical_residual,0.,1.,xtol=1e-9)
    require(abs(empirical_residual(solution))<1e-6,'Did not reproduce Gross target')
    rates={k:{**v,'reference_rate':v['original']} for k,v in ctx['groups']['met_plc'].items()}
    fit=dict(fraction=solution,observed_relative_excess=target,samples=samples,kinetic_rates=rates,
             parent_sha256=ctx['model_sha'],donor_fit_sha256=sha(HGF_FIT),route_plan_sha256=sha(PLAN),
             fit_scorer_sha256=sha(Path(__file__)),exclusions=['Chodosh RNA','Accornero ERK','Accornero AKT','Lyashenko AKT'])
    xml=model_xml(fit);fit['sbml_sha256']=sha256(xml.encode()).hexdigest()
    if export:
        export.write_text(xml)
    return fit


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--export',type=Path)
    args=cli.parse_args();save(OUTPUT,estimate(args.export))
