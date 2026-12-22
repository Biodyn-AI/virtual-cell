"""Certify native product identities and freeze native protein-stock responses to OSM."""
import csv
from collections import defaultdict
from io import StringIO
from pathlib import Path
import re

import libsbml
import numpy as np

from forecast_osm_stat3_rna import FORECAST
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha
from simulate_egfr_kinase_block import OBS
from simulate_mcf10a_osm import simulate
from vhcell.ieg_protein import read_observables

OUT = RESULTS/"osm_native_whole_protein_forecast.json.gz"


def certify_pool(members, rates, translations):
    """Check molecular rather than compartment-volume weighted stoichiometry for every reaction."""
    births = [rx for rx,terms in rates.items() if sum(members.get(s,0)*n for s,n in terms.items()) > 1e-9]
    known = sorted(set(births) & set(translations))
    genes = {translations[rx] for rx in known}
    return next(iter(genes)) if len(genes)==1 else None, known, sorted(set(births) - set(known))


def vectors(model,species,roster,manifest):
    rates,translations = {},{}
    for rx in model.getListOfReactions():
        key=rx.getId()
        terms=defaultdict(float)
        for direction,items in ((-1,rx.getListOfReactants()),(1,rx.getListOfProducts())):
            for item in items:
                terms[item.getSpecies()] += direction*item.getStoichiometry()
        rates[key] = terms
        if re.fullmatch(r"vTL\d+",key):
            symbols = set(re.findall(r"\bm_([A-Za-z0-9_]+)\b",libsbml.formulaToL3String(rx.getKineticLaw().getMath())))
            require(len(symbols)==1,"Unresolved translation reaction "+key)
            translations[key] = symbols.pop()
    rows = list(csv.DictReader(StringIO(read_observables(OBS)),delimiter="\t"))
    candidates = defaultdict(list)
    for column in list(rows[0])[1:]:
        members={r[""]:float(r[column]) for r in rows if float(r[column])}
        gene,births,stray = certify_pool(members,rates,translations)
        eligible = gene in roster and not stray and set(members)<=set(species) and min(members.values())>0
        manifest[column] = dict(gene=gene,translation_sources=births,other_positive_sources=stray,
                                eligible=eligible,members=members if eligible else {})
        if eligible:
            candidates[gene].append(column)
    weights = {}
    for gene,columns in candidates.items():
        if len(columns)>1:
            for c in columns:
                manifest[c].update(eligible=False,duplicate_columns=columns)
            continue
        v=np.zeros(len(species))
        for s,count in manifest[columns[0]]["members"].items():
            compartment=model.getSpecies(s).getCompartment()
            v[species.index(s)] = count*model.getCompartment(compartment).getSize()
        weights[gene] = v
    return weights


def freeze():
    native=RESULTS/"osm_native_finite_tight.json.gz"
    original=read_json(native)
    manifest={}
    roster = set(read_json(FORECAST)["genes"])|{"FOS","MYC","DUSP6"}
    enriched=simulate("tight",lambda m,s:vectors(m,s,roster,manifest))
    require(enriched["sbml_sha256"]==original["sbml_sha256"],"Different native model")
    results={}
    for arm,report in enriched["arms"].items():
        old=original["arms"][arm]
        require(report["rna_nM"]==old["rna_nM"] and report["finite_states"]==old["finite_states"],
                "New observers changed earlier RNA or metabolic output")
        valid = {v["gene"] for v in manifest.values() if v["eligible"]}
        results[arm] = {g:report["total_proteins_nmol"][g] for g in sorted(valid)}
    return dict(minutes=enriched["minutes"],proteins=results,observable_certificates=manifest,
                previous_sha256=sha(native),sbml_sha256=original["sbml_sha256"],map_sha256=sha(OBS),
                plan_sha256=sha(ROOT/"docs/OSM_WHOLE_PROTEIN_PLAN.md"),script_sha256=sha(Path(__file__)))


if __name__ == "__main__":
    save(OUT,freeze())
