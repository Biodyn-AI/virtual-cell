"""Select gene-specific physical protein stocks and forecast the Hillis treatment before reporter readout."""
import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
from io import StringIO
from pathlib import Path
import re

import libsbml
import numpy as np

from fit_erk_rna_response import background, solve
from forecast_hillis_myc import CLOCKS
from score_flat90_transfer import REG, ROOT, RESULTS, read_json, require, save, sha
from simulate_egfr_kinase_block import OBS
from vhcell.ieg_protein import read_observables
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS


def owner(balance, births, empty_sinks):
    sources=set()
    for rx,net in balance.items():
        if not net:
            continue
        if net < 0 and rx in empty_sinks:
            continue
        if rx not in births or (net,False)!=(births[rx][0],births[rx][2]):
            return None
        sources.add(births[rx][1])
    return next(iter(sources)) if len(sources)==1 else None


def stock_observers(model,species,genes):
    table=list(csv.DictReader(StringIO(read_observables(OBS)),delimiter='\t'))
    columns=list(table[0])[1:]
    selected=[r for r in table if r[""] in species]
    require(len(selected)==len(table),"A native protein state is missing")
    abundance={r[""]:np.array([float(r[c]) for c in columns]) for r in selected}
    births={}
    empty_sinks=set()
    balances=[{} for _ in columns]
    for rx in model.getListOfReactions():
        rid=rx.getId()
        weights=Counter()
        for sign,group in ((-1,rx.getListOfReactants()),(1,rx.getListOfProducts())):
            for ref in group:
                weights[ref.getSpecies()]+=sign*ref.getStoichiometry()
        if re.fullmatch(r"vTL\d+",rid):
            src=set(re.findall(r"\bm_([A-Za-z0-9]+)\b",libsbml.formulaToL3String(rx.getKineticLaw().getMath())))
            require(len(src)==1 and rx.getNumProducts()==1 and rx.getNumReactants()==0,"Ambiguous translation")
            births[rid]=(rx.getProduct(0).getStoichiometry(),next(iter(src)),rx.getReversible())
        if rx.getNumProducts()==0 and not rx.getReversible():
            empty_sinks.add(rid)
        delta=sum((q*abundance[s] for s,q in weights.items() if s in abundance),np.zeros(len(columns)))
        for i in np.flatnonzero(delta):
            balances[i][rid]=float(delta[i])
    by_gene=defaultdict(list)
    for i,column in enumerate(columns):
        gene=owner(balances[i],births,empty_sinks)
        if gene in genes:
            by_gene[gene].append((i,column))
    audit={}
    vectors={}
    for g,options in sorted(by_gene.items()):
        if len(options)!=1:
            continue
        i,col=options[0]
        forms={s:v[i] for s,v in abundance.items() if v[i]}
        volumes={s:model.getCompartment(model.getSpecies(s).getCompartment()).getSize() for s in forms}
        vectors[g]=np.array([forms.get(s,0.)*volumes.get(s,0.) for s in species])
        audit[g]=dict(column=col,forms=forms,net_sources_and_sinks=balances[i])
    require("MYC" in vectors and audit["MYC"]["forms"]=={"cMyc":1.},"Changed MYC observer")
    return vectors,audit


def forecast(profile,grade):
    registered=read_json(REG)["genes"]
    genes={g for g,r in registered.items() if r["quarantine"] is None}|{"MYC"}
    xml,_=build_research_profile(background(),profile,RESULTS)
    rhs=ConcentrationRHS(xml,{g:1722. if g=="INS" else 0. for g in LIGANDS})
    doc=libsbml.readSBMLFromString(xml)
    vectors,audit=stock_observers(doc.getModel(),rhs.species,genes)
    tol=1e-9 if grade=="tight" else 1e-8
    prep=solve(rhs,rhs.initial_state,[0,720,1080,1440],tol).y
    amounts={}
    for i,hours in enumerate((12,18,24),1):
        start=prep[:,i]
        mock=solve(rhs,start,CLOCKS,tol).y
        treated=solve(rhs,add_ligand_bolus(rhs.species,start,"E",1.56),CLOCKS,tol).y
        amounts[str(hours)]={g:dict(mock=(w@mock).tolist(),egf=(w@treated).tolist()) for g,w in vectors.items()}
    return dict(profile=profile,grade=grade,minutes=CLOCKS,stocks_nmol=amounts,identity=audit,
                eligible_genes=sorted(audit),unresolved=sorted(genes-set(audit)),sbml_sha256=sha256(xml.encode()).hexdigest(),
                plan_sha256=sha(ROOT/"docs/HILLIS_MULTIPROTEIN_FORECAST_PLAN.md"),observables_sha256=sha(OBS),runner_sha256=sha(Path(__file__)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",required=True,choices=("mixed-cycle","flat90-pol2"))
    p.add_argument("--grade",required=True,choices=("tight","standard"))
    a=p.parse_args()
    save(RESULTS/f"hillis_panel_{a.profile}_{a.grade}.json.gz",forecast(a.profile,a.grade))
