"""Execute the two-day pERK/pSTAT3 promoter program inside native MCF10A signaling and metabolism."""
import argparse
import gzip
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

import libsbml
import numpy as np

from fit_erk_rna_response import background,solve
from forecast_osm_egf_convergence import COMBINED
from forecast_osm_egf_donor_counts import COUNTS
from forecast_osm_stat3_rna import FORECAST,MINUTES
from forecast_osm_timed_production import OUT
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha
from score_osm_timed_production import SEAL
from simulate_mcf10a_gefitinib import finite,funded,restart_ledger
from simulate_mcf10a_osm import SWITCH,driver_expression
from vhcell.erk_rna_response import transcription_map
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

BASAL=RESULTS/"osm_egf_timed_native_basal.json.gz"
COUNT_BASAL=RESULTS/"osm_egf_native_count_basal.json.gz"
COVERAGE=("fragments10","fragments20","TPM1")
EGF="EGF_10ng_per_mL_transcription"
TIMES=[0,60,240,480,1440,2160,2880]


def joint_change(a,b,osm,egf):
    x=f"(({a:.17g})*({osm}))"
    y=f"(({b:.17g})*({egf}))"
    if a*b>0:
        comparison=">" if a>0 else "<"
        return f"piecewise({x},{x}{comparison}{y},{y})"
    return f"({x}+{y})"


def count_program(coverage):
    require(coverage in COVERAGE and sha(COUNTS)=="c7ab8e6669bcc6e5a585ee21e1c1a1117f3f30f15631b6dd718a8ec8ae1a0298","Changed count donor")
    return {g:rec["programs"][coverage] for g,rec in read_json(COUNTS)["genes"].items()
            if any(v["gains"] is not None for v in rec["programs"][coverage].values())}


def withdrawn_rates(extended=False):
    require(sha(OUT)==SEAL,"Timed promoter forecast changed")
    genes={g for g,v in read_json(OUT)["genes"].items() if v["eligible"]}
    if extended:
        genes.update(count_program("fragments10"))
    base=background()
    parent,_=build_research_profile(base,"flat90-pol2",RESULTS)
    cell=ConcentrationRHS(parent,dict.fromkeys(LIGANDS,0.))
    mapping=transcription_map(ElementTree.fromstring(parent),genes)
    prep=solve(cell,cell.initial_state,[0,1080],1e-9)
    cell(1080*60,prep.y[:,-1])
    ids=list(cell.roadrunner.model.getReactionIds())
    rates=cell.roadrunner.model.getReactionRates()
    source={g:dict(birth=mapping[g][0],rate=float(rates[ids.index(mapping[g][0])]),rna_nM=float(prep.y[cell.species.index("m_"+g),-1]))
            for g in sorted(genes)}
    require(len(source)==(88 if extended else 83) and min(x["rate"] for x in source.values())>0,"Unresolved basal transcription")
    return dict(genes=source,conditioning_minutes=1080,parent_sha256=sha256(parent.encode()).hexdigest(),forecast_sha256=SEAL)


def model_xml(coverage=None):
    require(sha(OUT)==SEAL,"Changed timed production")
    require(sha(BASAL)=="76f9b04653a9154dd1e60fe01b0704dfd01f6db1a95e9e5f200f42d24d7e6204","Changed archived basal reaction rates")
    source=read_json(COUNT_BASAL if coverage else BASAL)
    forecast=read_json(OUT)
    extra=count_program(coverage) if coverage else {}
    if coverage:
        require(sha(COUNT_BASAL)=="f551af1f9d7ccad0e6e286f00fbb2538d69fa0f11d544ae2859c50f50c9bda36","Changed withdrawn count-reference rates")
        require(set(source["genes"])==set(read_json(BASAL)["genes"])|set(count_program("fragments10")),
                "Wrong extended basal measurement roster")
    base=background()
    parent,_=build_research_profile(base,"flat90-pol2",RESULTS)
    require(sha256(parent.encode()).hexdigest()==source["parent_sha256"] and source["forecast_sha256"]==SEAL,"Basal parent mismatch")
    document=libsbml.readSBMLFromString(parent)
    model=document.getModel()
    for name in (SWITCH,EGF):
        require(model.getElementBySId(name) is None,"Duplicate ligand switch")
        p=model.createParameter()
        p.setId(name)
        p.setValue(0.)
        p.setUnits("dimensionless")
        p.setConstant(True)
    osm,egf=(f"{switch}*{driver_expression(MINUTES,signal)}" for switch,signal in (
        (SWITCH,read_json(FORECAST)["driver"]),(EGF,read_json(COMBINED)["measured_erk_driver"])))
    for g,basal in source["genes"].items():
        if not forecast["genes"][g]["eligible"] and g not in extra:
            continue
        reaction=model.getReaction(basal["birth"])
        require(reaction.getNumProducts()==1 and reaction.getProduct(0).getSpecies()=="m_"+g,"Basal transcription gene mismatch")
        law=reaction.getKineticLaw()
        original=libsbml.formulaToL3String(law.getMath())
        gains=extra.get(g,forecast["genes"][g])
        osm_only=gains["EGF"]["gains"] is None
        require(gains["OSM"]["gains"] is not None,"Unregistered EGF-only supplemental program")
        paired=zip(gains["OSM"]["gains"],[0.,0.] if osm_only else gains["EGF"]["gains"],strict=True)
        early,late=(joint_change(a,b,osm,egf) for a,b in paired)
        gain=f"piecewise({early},time < 86400,{late})"
        formula=f"piecewise({original},{SWITCH}+{EGF}==0,{basal['rate']:.17g}*(1+{gain}))"
        if osm_only:
            # The single rescued OSM-only promoter retains its native response to a physical EGF bolus.
            formula=f"piecewise({original},{SWITCH}==0,({original})*(1+{gain}),{EGF}>0,{basal['rate']:.17g}*(1+{gain}))"
        require(law.setMath(libsbml.parseL3Formula(formula))==libsbml.LIBSBML_OPERATION_SUCCESS,"Invalid timed birth")
    return base,libsbml.writeSBMLToString(document)


def simulate(grade,coverage=None):
    base,xml=model_xml(coverage)
    cell=ConcentrationRHS(xml,dict.fromkeys(LIGANDS,0.))
    ledger,ledger_sha=finite.load_reference_ledger()
    laws,refs,lengths,initials=finite.funding_inputs(xml,ledger,reference_sbml=base,expanded=True)
    tolerance=1e-9 if grade=="tight" else 1e-8
    prep=solve(cell,cell.initial_state,[0,1080],tolerance,dense=True)
    prepared,pa=funded(prep,cell.species,laws,lengths,initials[grade],grade,[0,1080])
    initial=restart_ledger(prepared[:,-1])
    genes=[*read_json(OUT)["genes"],"MYC","DUSP6","FOS"]
    indices=[cell.species.index("m_"+g) for g in genes]
    basal_path=COUNT_BASAL if coverage else BASAL
    basal=read_json(basal_path)
    stored=[r["rna_nM"] for r in basal["genes"].values()]
    current=[prep.y[cell.species.index("m_"+g),-1] for g in basal["genes"]]
    require(np.max(abs(np.log2(np.array(current)/stored)))<1e-5,"Altered native preparation")
    arms={}
    for name,os,eg in (("PBS",0,0),("OSM",1,0),("EGF",0,1),("EGF_OSM",1,1)):
        cell.roadrunner[SWITCH]=os
        cell.roadrunner[EGF]=eg
        start=add_ligand_bolus(cell.species,prep.y[:,-1],"E",eg*1.56)
        signal=solve(cell,start,TIMES,tolerance,dense=True)
        reserve,audit=funded(signal,cell.species,laws,lengths,initial,grade,TIMES,bounded_numeric_jacobian=True,
                             maximum_minutes=2880,stop_at_ntp_reserve=True)
        require(np.all(signal.y[indices]>0) and np.min(reserve)>=0,"Unphysical timed stocks")
        arms[name]=dict(rna_nM=dict(zip(genes,signal.y[indices].tolist())),finite_states=reserve.T.tolist(),audit=audit)
    return dict(minutes=TIMES,grade=grade,native_states=len(cell.species),finite_names=[*finite.NAMES[:28],*[g+"_meter" for g in lengths]],
                per_chain={g:r["per_chain"] for g,r in refs.items()},sbml_sha256=sha256(xml.encode()).hexdigest(),forecast_sha256=SEAL,
                basal_sha256=sha(basal_path),ledger_sha256=ledger_sha,prepared_audit=pa,arms=arms)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation",choices=("basal","export","standard","tight"))
    cli.add_argument("--coverage",choices=COVERAGE,help="Apply clock-specific coverage to weak donor genes")
    args=cli.parse_args()
    if args.operation=="basal":
        save(COUNT_BASAL if args.coverage else BASAL,withdrawn_rates(bool(args.coverage)))
    elif args.operation=="export":
        _,xml=model_xml(args.coverage)
        coverage_suffix="-"+args.coverage if args.coverage else ""
        path=ROOT/f"models/MCF10A-OSM-EGF-timed{coverage_suffix}.xml.gz"
        body=gzip.compress(xml.encode(),mtime=0)
        if path.exists():
            require(path.read_bytes()==body,"Existing timed export differs")
        else:
            path.write_bytes(body)
        print(sha256(xml.encode()).hexdigest())
    else:
        mode=args.coverage+"_" if args.coverage else ""
        save(RESULTS/f"osm_egf_timed_native_{mode}{args.operation}.json.gz",simulate(args.operation,args.coverage))
