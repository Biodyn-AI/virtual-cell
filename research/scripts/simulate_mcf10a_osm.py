"""Apply the measured 10 ng/mL OSM input to native MCF10A production and finite translation."""
import argparse
import gzip
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

import libsbml
import numpy as np

from fit_erk_rna_response import background, solve
from forecast_osm_stat3_rna import FORECAST
from score_flat90_transfer import RESULTS, read_json, require, save, sha
from score_osm_rna_transfer import SEAL
from simulate_egfr_kinase_block import protein_weights
from simulate_mcf10a_gefitinib import finite, funded, restart_ledger
from vhcell.erk_rna_response import transcription_map
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

SWITCH = "OSM_10ng_per_mL"
TIMES = [0,60,240,480,1440]


def driver_expression(minutes, signal):
    require(len(minutes) == len(signal) >= 2 and minutes[0] == 0 and np.all(np.diff(minutes)>0) and
            np.isfinite(signal).all() and min(signal)>=0 and max(signal)<=1, "Invalid OSM signal course")
    clauses = []
    for i,delta in enumerate(np.diff(minutes)):
        t0, t1 = 60*minutes[i], 60*minutes[i+1]
        rate = (signal[i+1]-signal[i])/(60*delta)
        clauses.extend([f"({signal[i]:.17g}+({rate:.17g})*(time-{t0}))",f"time < {t1}"])
    clauses.append(f"{signal[-1]:.17g}")
    return "piecewise(" + ",".join(clauses) + ")"


def native_model():
    require(sha(FORECAST)==SEAL, "Changed OSM donor")
    donor = read_json(FORECAST)
    base = background()
    parent,_ = build_research_profile(base,"flat90-pol2",RESULTS)
    doc = libsbml.readSBMLFromString(parent)
    model = doc.getModel()
    require(model.getElementBySId(SWITCH) is None, "Duplicate OSM switch")
    switch = model.createParameter()
    switch.setId(SWITCH)
    switch.setUnits("dimensionless")
    switch.setValue(0.)
    switch.setConstant(True)
    source = driver_expression(donor["minutes"],donor["driver"])
    mapping = transcription_map(ElementTree.fromstring(parent),set(donor["genes"]))
    changed = {}
    for gene,settings in sorted(donor["genes"].items()):
        gain = settings["fits"]["pSTAT3"]["gain"]
        if gain == 0:
            continue
        birth = model.getReaction(mapping[gene][0])
        require(-.95 <= gain <= 8 and birth.getNumProducts()==1 and birth.getProduct(0).getSpecies()=="m_"+gene,
                "Unsupported gain or native birth reaction")
        law = birth.getKineticLaw()
        native = libsbml.formulaToL3String(law.getMath())
        formula = f"({native})*(1+({gain:.17g})*{SWITCH}*{source})"
        require(law.setMath(libsbml.parseL3Formula(formula)) == libsbml.LIBSBML_OPERATION_SUCCESS,"Invalid OSM birth law")
        changed[gene] = birth.getId()
    require(len(changed)==83, "Wrong OSM transcription roster")
    return base,libsbml.writeSBMLToString(doc),changed,donor


def simulate(grade, extra_proteins=None):
    base,xml,changed,donor = native_model()
    signature = sha256(xml.encode()).hexdigest()
    cell = ConcentrationRHS(xml,dict.fromkeys(LIGANDS,0.))
    doc = libsbml.readSBMLFromString(xml)
    proteins,_ = protein_weights(doc.getModel(),cell.species)
    if extra_proteins is not None:
        proteins.update(extra_proteins(doc.getModel(),cell.species))
    genes = [*donor["genes"], "MYC", "FOS", "DUSP6"]
    indices = [cell.species.index("m_"+g) for g in genes]
    ledger,source_sha = finite.load_reference_ledger()
    laws,refs,lengths,initials = finite.funding_inputs(xml,ledger,reference_sbml=base,expanded=True)
    precision = 1e-9 if grade=="tight" else 1e-8
    prep = solve(cell,cell.initial_state,[0,1080],precision,dense=True)
    conditioned,prep_audit = funded(prep,cell.species,laws,lengths,initials[grade],grade,[0,1080])
    initial = restart_ledger(conditioned[:,-1])
    arms = {}
    for label,egf,osm in (("PBS",0,0),("OSM",0,1),("EGF",1.56,0),("EGF_OSM",1.56,1)):
        cell.roadrunner[SWITCH] = osm
        state = add_ligand_bolus(cell.species,prep.y[:,-1],"E",egf)
        signal = solve(cell,state,TIMES,precision,dense=True)
        resource,audit = funded(signal,cell.species,laws,lengths,initial,grade,TIMES,bounded_numeric_jacobian=True)
        require(signal.y[indices].min()>0 and resource.min()>=0, "Nonphysical stocks")
        arms[label] = dict(rna_nM=dict(zip(genes,signal.y[indices].tolist())),
                           total_proteins_nmol={g:(w@signal.y).tolist() for g,w in proteins.items()},
                           finite_states=resource.T.tolist(), audit=audit)
    return dict(grade=grade, minutes=TIMES, conditioning_minutes=1080, EGF_nM=1.56, OSM_ng_per_mL=10,
                native_states=len(cell.species), laws=changed, sbml_sha256=signature, driver_sha256=SEAL,
                ledger_sha256=source_sha, finite_names=[*finite.NAMES[:28],*[g+"_meter" for g in lengths]],
                per_chain={g:r["per_chain"] for g,r in refs.items()}, prepared_audit=prep_audit, arms=arms)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--grade",choices=("standard","tight"),default="tight")
    cli.add_argument("--export",type=Path,help="Write the SBML with the complete pSTAT3 time course embedded")
    args = cli.parse_args()
    if args.export:
        _,xml,_,_ = native_model()
        encoded = gzip.compress(xml.encode(),mtime=0)
        if args.export.exists():
            require(args.export.read_bytes()==encoded,"Existing SBML export differs")
        else:
            args.export.write_bytes(encoded)
        print(sha256(xml.encode()).hexdigest())
    else:
        save(RESULTS/f"osm_native_finite_{args.grade}.json.gz",simulate(args.grade))
