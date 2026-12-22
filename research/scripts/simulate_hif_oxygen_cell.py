"""Apply oxygen-dependent RNA synthesis to the existing OSM/EGF native model and finite chemistry."""
import argparse
import gzip
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

import libsbml
import numpy as np

from fit_erk_rna_response import solve
from forecast_hif_oxygen_rna import OUT
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha
from score_hif_oxygen_rna import SEAL
from simulate_mcf10a_gefitinib import finite,funded,restart_ledger
from simulate_osm_egf_timed_cell import model_xml
from vhcell.erk_rna_response import transcription_map
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

SWITCH="oxygen_1pct_response"
TIMES=[0,60,180,480,1440]


def oxygen_factor(switch,gains):
    early,late=gains
    require(-.95<=early<=8 and -.95<=late<=8,"Invalid oxygen synthesis gain")
    return f"(1+{switch}*piecewise(({early:.17g}),time < 10800,({late:.17g})))"


def oxygen_model():
    base,parent=model_xml("fragments10")
    parent_sha=sha256(parent.encode()).hexdigest()
    require(parent_sha=="daabc0a836e7beee9e0ebfacfcfe3e460eb3284f01ab37d197bb5c8308906eed" and sha(OUT)==SEAL,
            "Wrong ligand parent or oxygen calibration")
    source=read_json(OUT)
    genes={g:r["wt"]["gains"] for g,r in source["genes"].items() if r["eligible"]}
    lookup=transcription_map(ElementTree.fromstring(parent),set(genes))
    doc=libsbml.readSBMLFromString(parent)
    model=doc.getModel()
    require(len(genes)==85 and model.getElementBySId(SWITCH) is None,"Changed oxygen roster or switch")
    p=model.createParameter()
    p.setId(SWITCH)
    p.setConstant(True)
    p.setValue(0.)
    p.setUnits("dimensionless")
    for g,gains in sorted(genes.items()):
        reaction=model.getReaction(lookup[g][0])
        require(reaction.getNumProducts()==1 and reaction.getProduct(0).getSpecies()=="m_"+g,"Wrong oxygen target")
        law=reaction.getKineticLaw()
        original=libsbml.formulaToL3String(law.getMath())
        update=f"({original})*{oxygen_factor(SWITCH,gains)}"
        require(law.setMath(libsbml.parseL3Formula(update))==libsbml.LIBSBML_OPERATION_SUCCESS,"Invalid oxygen mechanism")
    return base,libsbml.writeSBMLToString(doc),parent_sha


def run(grade):
    base,xml,parent=oxygen_model()
    ledger,ledger_sha=finite.load_reference_ledger()
    laws,refs,lengths,initials=finite.funding_inputs(xml,ledger,reference_sbml=base,expanded=True)
    tolerance=1e-9 if grade=="tight" else 1e-8
    genes=[*read_json(OUT)["genes"],"MYC","FOS","DUSP6"]
    runs={}
    for context,ligands,hours in (("growth",{"E":1.56,"INS":861.},24),("withdrawn",{},18)):
        cell=ConcentrationRHS(xml,{k:ligands.get(k,0.) for k in LIGANDS})
        ix=[cell.species.index("m_"+g) for g in genes]
        prep=solve(cell,cell.initial_state,[0,60*hours],tolerance,dense=True)
        pools,pa=funded(prep,cell.species,laws,lengths,initials[grade],grade,[0,60*hours],bounded_numeric_jacobian=True)
        initial=restart_ledger(pools[:,-1])
        arms={}
        for label,activation in (("20pct",0.),("1pct",1.)):
            cell.roadrunner[SWITCH]=activation
            signal=solve(cell,prep.y[:,-1],TIMES,tolerance,dense=True)
            stocks,audit=funded(signal,cell.species,laws,lengths,initial,grade,TIMES,stop_at_ntp_reserve=True)
            require(np.min(signal.y[ix])>0 and stocks.min()>=0,"Negative oxygen-coupled stock")
            arms[label]=dict(rna_nM=dict(zip(genes,signal.y[ix].tolist())),finite_states=stocks.T.tolist(),audit=audit)
        runs[context]=dict(arms=arms,preparation_hours=hours,ligands_nM=ligands,preparation_audit=pa)
    return dict(grade=grade,minutes=TIMES,runs=runs,native_states=len(cell.species),
                finite_names=[*finite.NAMES[:28],*[g+"_meter" for g in lengths]],per_chain={g:r["per_chain"] for g,r in refs.items()},
                forecast_sha256=SEAL,parent_sha256=parent,sbml_sha256=sha256(xml.encode()).hexdigest(),ledger_sha256=ledger_sha)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation",choices=("export","standard","tight"))
    command=cli.parse_args().operation
    if command=="export":
        _,xml,_=oxygen_model()
        path=ROOT/"models/MCF10A-OSM-EGF-oxygen.xml.gz"
        body=gzip.compress(xml.encode(),mtime=0)
        if path.exists():
            require(path.read_bytes()==body,"Existing oxygen model differs")
        else:
            path.write_bytes(body)
        print(sha256(xml.encode()).hexdigest())
    else:
        save(RESULTS/f"hif_oxygen_native_{command}.json.gz",run(command))
