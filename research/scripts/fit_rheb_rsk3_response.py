"""Calibrate distinct delayed promoter gains on two prespecified human-cell RNA contrasts."""
import argparse
from hashlib import sha256
from math import log2
from statistics import mean

import libsbml
from scipy.optimize import brentq

from fit_erk_rna_response import background,solve
from forecast_benary_single_cell import kinase_targets
from score_flat90_transfer import RESULTS,ROOT,read_json,require,save,sha
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

GENES=('RHEB','RPS6KA2')
PLAN=ROOT/'docs/RHEB_RSK3_RNA_TRANSFER_PLAN.md'
PARENT='84f4dbff7108e536a7533016a9db8369a673fc3b218a394f72f9fb915a1ed216'


def gene_gain(gene):
    require(gene in GENES,'Unenrolled target')
    return 'flat_response_gain_'+gene


def build(gene,gain=None):
    model,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    require(sha256(model.encode()).hexdigest()==PARENT,'Parent identity changed')
    doc=libsbml.readSBMLFromString(model)
    sbml=doc.getModel()
    rid,=[r.getId() for r in sbml.getListOfReactions() if r.getId().startswith('vTC') and
          r.getNumProducts()==1 and r.getProduct(0).getSpecies()=='m_'+gene]
    birth=libsbml.formulaToL3String(sbml.getReaction(rid).getKineticLaw().getMath())
    parameter=sbml.getParameter(gene_gain(gene))
    require(parameter and gene_gain(gene) in birth and 'cycle_delayed_growth_activity' in birth,'Unexpected promoter')
    original=parameter.getValue()
    if gain is not None:
        require(-8<=gain<=8 and parameter.setValue(gain)==0,'Invalid edited delayed promoter')
        model=libsbml.writeSBMLToString(doc)
    return model,original,rid,kinase_targets(sbml)


def run_scenario(xml,rates,study,gene,tol):
    broad=study=='Broad'
    ligands={g:({'E':1.56,'INS':861.}.get(g,0.) if broad else 0.) for g in LIGANDS}
    rhs=ConcentrationRHS(xml,ligands)
    hours={'Broad':24,'Benary':48,'Koeberlin':48,'medium60':60,'medium36':36,'Gross_HGF':18,'Chodosh':18}[study]
    clocks={'Broad':[0,180,1440],'Benary':[0,300,900],'Koeberlin':[0,540,720,900],
            'medium60':[0,180,360,540,720,900,1440],'medium36':[0,720],
            'Gross_HGF':[0,1440,2880],'Chodosh':[0,240]}[study]
    prepared=solve(rhs,rhs.initial_state,[0,hours*60],tol).y[:,-1]
    idx=rhs.species.index('m_'+gene)
    if study=='Benary':
        start=solve(rhs,add_ligand_bolus(rhs.species,prepared,'E',1.17),[0,900],tol).y[:,-1]
    else:
        start=prepared.copy()
    def stock(state,arm=None,residual=1.):
        for target in ('MEK','PI3K'):
            for rate,value in rates[target].values():
                rhs.roadrunner[rate]=value*(residual if arm==target else 1.)
        return solve(rhs,state,clocks,tol).y[idx].tolist()
    def fold(values,reference):
        return [log2(a/b) for a,b in zip(values,reference)]
    vehicle=stock(start)
    own=[float(prepared[idx])]*len(clocks)
    if study in ('Benary','Broad'):
        contrasts={arm:fold(stock(start,arm,.1),vehicle) for arm in (('MEK','PI3K') if study=='Benary' else ('MEK',))}
        if study=='Benary':
            contrasts['EGF']=fold(vehicle,own)
    elif study=='Chodosh':
        from fit_hgf_signal_availability import FIT,HGF_MASS
        fraction=read_json(FIT)['fraction']
        contrasts={str(d):fold(stock(add_ligand_bolus(rhs.species,start,'HGF',d*fraction/HGF_MASS)),vehicle)
                   for d in (1,3,7.5,15,30)}
    else:
        if study=='Gross_HGF':
            bolus=add_ligand_bolus(rhs.species,start,'HGF',40/79.7)
        else:
            bolus=add_ligand_bolus(rhs.species,start,'E',3.12)
            if study.startswith('medium'):
                bolus=add_ligand_bolus(rhs.species,bolus,'INS',1722.)
        contrasts={'RNA':fold(stock(bolus),vehicle if study=='Gross_HGF' else own)}
    return dict(minutes=clocks,log2=contrasts)


def path(gene,suffix):
    return RESULTS/f'{gene.lower()}_delayed_response_{suffix}.json.gz'


def fit(gene):
    if gene=='RHEB':
        source=RESULTS/'benary_single_cell_external_score.json.gz'
        row=read_json(source)['observations']['MEK']['median_ratio'][gene][1]
        require(row['eligible'] and len(row['replicates'])==2 and min(row['replicates'])>0,'Expected two concordant donor samples')
        target=mean(row['replicates']);study='Benary';arm='MEK';slot=2
    else:
        source=RESULTS/'e2f1_induction_conditional_score.json.gz'
        readings=read_json(source)['observed_log2']['koeberlin_9h'][gene]
        require(len(readings)==3 and min(readings)>1.,'Expected three induced biological labels')
        target=min(readings);study='Koeberlin';arm='RNA';slot=1
    _,native,reaction,_=build(gene)
    trials={}
    def difference(gain):
        if gain not in trials:
            xml,_,_,rates=build(gene,gain)
            trials[gain]=run_scenario(xml,rates,study,gene,1e-9)['log2'][arm][slot]
        return trials[gain]-target
    difference(native)
    a,b=-8.,8.
    chosen=brentq(difference,a,b,xtol=1e-6) if difference(a)*difference(b)<=0 else None
    digest=None
    if chosen is not None:
        require(abs(difference(chosen))<1e-5,'Calibrated donor did not reproduce')
        digest=sha256(build(gene,chosen)[0].encode()).hexdigest()
    return dict(target=gene,donor=study,source_sha256=sha(source),target_log2=target,parent_sha256=PARENT,
                native_gain=native,selected_gain=chosen,sbml_sha256=digest,reaction=reaction,trials=trials,plan_sha256=sha(PLAN))


def forecast(gene,grade):
    fit_record=read_json(path(gene,'fit'))
    require(fit_record['selected_gain'] is not None,'Donor outside the modeled interval')
    studies=('Benary','Broad','medium60') if gene=='RHEB' else ('Koeberlin','medium36','medium60','Gross_HGF','Chodosh')
    output={}
    for name,gain,digest in [('native',None,PARENT),('revised',fit_record['selected_gain'],fit_record['sbml_sha256'])]:
        xml,_,_,rates=build(gene,gain)
        require(sha256(xml.encode()).hexdigest()==digest,'Forecast model identity changed')
        output[name]={s:run_scenario(xml,rates,s,gene,1e-9 if grade=='tight' else 1e-8) for s in studies}
    return dict(target=gene,fit_sha256=sha(path(gene,'fit')),grade=grade,studies=output)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('gene',choices=GENES)
    cli.add_argument('action',choices=['fit','tight','standard'])
    args=cli.parse_args()
    save(path(args.gene,args.action),fit(args.gene) if args.action=='fit' else forecast(args.gene,args.action))
