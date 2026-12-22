"""Withdraw native catalytic routes separately and trace MET-to-Ras, ERK and AKT signaling."""
import argparse
from collections import Counter,defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha

PLAN=ROOT/'docs/HGF_MET_PARALLEL_ROUTES_PLAN.md'
EXPECTED={'met_sos':{'vRP21_20','vRP21_21','vRP24_20','vRP24_21'},'met_plc':{'vRP27_20','vRP27_21'},
          'met_pi3k1':{'vRP30_20','vRP30_21'},'met_pi3k2':{'vRP33_20','vRP33_21'},'shared_rasgrp':{'vP56'}}
SCENARIOS={'native':(), 'met_sos':('met_sos',),'met_plc':('met_plc',),'met_sos_plc':('met_sos','met_plc'),
           'met_pi3k1':('met_pi3k1',),'met_pi3k2':('met_pi3k2',),'met_pi3ks':('met_pi3k1','met_pi3k2'),
           'all_met_routes':('met_sos','met_plc','met_pi3k1','met_pi3k2'),
           'shared_rasgrp':('shared_rasgrp',),'met_sos_and_rasgrp':('met_sos','shared_rasgrp')}
SHARDS=(('native','met_sos','met_plc','met_sos_plc'),
        ('met_pi3k1','met_pi3k2','met_pi3ks'),('all_met_routes','shared_rasgrp','met_sos_and_rasgrp'))
CLOCKS=np.arange(0,60.25,.5)
LIGANDS={'vehicle':('HGF',0.),'EGF':('E',1.56),'HGF':('HGF',40/79.7)}


def classify_catalysis(substrate,products):
    if substrate=='RasD_DAG_GRP' and 'RasT' in products:
        group,expected='shared_rasgrp',{'RasT':1.,'DAG_GRP':1.}
    elif substrate.startswith('pHGF_Met_'):
        patterns=(('met_sos','_G2_SOS_RasD','_RasD',{'RasT':1.}),
                  ('met_plc','_PLCg_PIP2','_PIP2',{'DAG':1.,'IP3':1.}),
                  ('met_pi3k1','_PI3K1_PIP2','_PIP2',{'PIP3':1.}),
                  ('met_pi3k2','_PI3K2_PIP','_PIP',{'PI3P':1.}))
        for group,suffix,ligand,right in patterns:
            if substrate.endswith(suffix) and set(right)&products.keys():
                expected={substrate.removesuffix(ligand):1.,**right}
                break
        else:
            return None
    else:
        return None
    require(products==expected,'Changed '+group+' catalytic products')
    return group


def unique_rate(formula,substrate,parameter_uses):
    match=re.fullmatch(r'(k\d+) \* '+re.escape(substrate)+r' \* Cytoplasm',formula)
    require(match is not None and parameter_uses.get(match[1])==1,'Catalytic constant is not unique')
    return match[1]


def context(tol):
    import libsbml
    from audit_egfr_ras_input_flux import annotate,stoichiometries
    from fit_erk_rna_response import background
    from fit_hgf_signal_availability import preparation
    from forecast_accornero_akt import DUAL,source_ledger
    from vhcell.rna_regulation_profiles import build_research_profile

    rhs,prepared,erk,digest=preparation(tol,18)
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    require(sha256(xml.encode()).hexdigest()==digest,'Different full-state preparation')
    doc=libsbml.readSBMLFromString(xml);model=doc.getModel()
    ledger,verified=source_ledger(model)
    weights,exchange,_=annotate(model,rhs)
    ras,mek=weights['RasT'],weights['ppMEK']
    pools={'GTP_Ras':ras,'ppMEK':mek,'ppERK':erk}
    for label,names in [('AKT_hydrophobic',DUAL),('total_AKT',set(ledger)),*[(n,{n}) for n in ('DAG','PIP3','PI3P')]]:
        w=np.zeros(len(rhs.species))
        for s in names:
            comp=model.getSpecies(s).getCompartment()
            w[rhs.species.index(s)]=model.getCompartment(comp).getSize()
        pools[label]=w

    formulas={r.getId():libsbml.formulaToL3String(r.getKineticLaw().getMath()) for r in model.getListOfReactions()}
    uses=Counter()
    for f in formulas.values():
        uses.update(set(re.findall(r'\bk\d+\b',f)))
    groups=defaultdict(dict);rates=list(rhs.roadrunner.model.getReactionIds())
    flux=defaultdict(list);edges={}
    for r in model.getListOfReactions():
        left=stoichiometries(r.getListOfReactants());right=stoichiometries(r.getListOfProducts())
        if len(left)!=1 or next(iter(left.values()))!=1.:
            continue
        substrate=next(iter(left));name=r.getId()
        group=classify_catalysis(substrate,right)
        if group:
            parameter=unique_rate(formulas[name],substrate,uses)
            value=model.getParameter(parameter).getValue()
            require(value>0,'Nonpositive native rate')
            groups[group][name]=dict(parameter=parameter,original=value,substrate=substrate,products=right)
            edges[name]={substrate:-1.,**right}
        for product,suffix,label in [('DAG','_PLCg_PIP2','PLC_DAG'),('PIP3','_PI3K1_PIP2','PI3K1_PIP3'),
                                     ('PI3P','_PI3K2_PIP','PI3K2_PI3P')]:
            if substrate.startswith('p') and substrate.endswith(suffix) and right.get(product)==1.:
                prefix='MET' if substrate.startswith('pHGF_Met_') else 'other_receptor'
                flux[f'{prefix}_{label}'].append(rates.index(name))
    require({g:set(v) for g,v in groups.items()}==EXPECTED,'Unexpected MET route membership')
    for label,v in exchange.items():
        for name,i in v:
            group='MET_SOS' if name in EXPECTED['met_sos'] else label
            flux['Ras_exchange_'+group].append(i)
    require(sum(len(v) for k,v in flux.items() if k.startswith('Ras_exchange_'))==60,'Changed Ras exchange census')
    for label in ('PLC_DAG','PI3K1_PIP3','PI3K2_PI3P'):
        require(len(flux['MET_'+label])==2 and len(flux['other_receptor_'+label])==27,'Changed catalytic lipid census')
    # Reconcile all eleven native reaction participants with the independently
    # pinned source matrix. Lipid products and free Ras-GTP are different reactions.
    with (ROOT/'data/sparced/input_files/StoicMat.txt').open() as f:
        rows=csv.reader(f,delimiter='\t');ids=next(rows);positions={k:ids.index(k) for k in edges}
        original={k:{} for k in edges}
        for row in rows:
            for k,i in positions.items():
                if float(row[i]):
                    original[k][row[0]]=float(row[i])
    require(original==edges,'Mismatch between source and running XML')
    return dict(rhs=rhs,prepared=prepared,groups=dict(groups),flux=dict(flux),pools=pools,model_sha=digest,
                source_ids=verified['source_sha256'],edges=edges,reaction_ids=rates)


def set_activities(ctx,removed,retention=0.):
    require(0<=retention<=1 and set(removed)<=set(ctx['groups']),'Unknown channel or scale')
    for group,details in ctx['groups'].items():
        for v in details.values():
            ctx['rhs'].roadrunner[v['parameter']]=v['original']*(retention if group in removed else 1.)


def run_one(ctx,removed,tol):
    from fit_hgf_signal_availability import trajectory
    set_activities(ctx,removed)
    rhs=ctx['rhs'];out={}
    for label,(ligand,dose) in LIGANDS.items():
        states=trajectory(rhs,ctx['prepared'],ligand,dose,CLOCKS,tol)
        amounts={k:(w@states).tolist() for k,w in ctx['pools'].items()}
        rates={k:[] for k in ctx['flux']}
        for minute,state in zip(CLOCKS,states.T):
            rhs(minute*60,state)
            actual=np.asarray(rhs.roadrunner.model.getReactionRates())
            for group,indices in ctx['flux'].items():
                rates[group].append(float(np.sum(actual[indices])))
        integral={k:float(np.trapezoid(v,CLOCKS*60)) for k,v in rates.items()}
        coarse={k:float(np.trapezoid(v[::2],CLOCKS[::2]*60)) for k,v in rates.items()}
        out[label]=dict(stock_nmol=amounts,forward_flux_nmol_per_s=rates,
                        cumulative_forward_nmol=integral,one_minute_integrals=coarse)
    return out


def shard(which,tol):
    ctx=context(tol)
    scenarios={label:run_one(ctx,SCENARIOS[label],tol) for label in SHARDS[which]}
    return dict(minutes=CLOCKS.tolist(),withdrawal_h=18,ligands_nM=LIGANDS,model_sha256=ctx['model_sha'],
                source_sha256=ctx['source_ids'],reactions=ctx['groups'],stoichiometry=ctx['edges'],
                monitored_flux_reactions={g:[ctx['reaction_ids'][i] for i in idx] for g,idx in ctx['flux'].items()},
                rtol=tol,scenarios=scenarios,scorer_sha256=sha(Path(__file__)),plan_sha256=sha(PLAN))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('shard',type=int,choices=(0,1,2))
    cli.add_argument('--tight',action='store_true');args=cli.parse_args()
    grade='tight' if args.tight else 'standard'
    save(RESULTS/f'met_parallel_routing_{args.shard}_{grade}.json.gz',shard(args.shard,1e-9 if args.tight else 1e-8))
