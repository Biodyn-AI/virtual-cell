"""Replay two evidence-selected YAP-dependent RNA synthesis reactions in the human cell model."""
import argparse
from hashlib import sha256
from math import exp, isfinite, log2
from pathlib import Path
from statistics import mean
import xml.etree.ElementTree as ET

import libsbml
import numpy as np

from fit_erk_rna_response import background, solve
from predict_egf_glycolysis import scaled
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha
from vhcell.erk_rna_response import transcription_map
from vhcell.rna_regulation_profiles import build_research_profile, PROFILE_DIGESTS
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

GENES = ("CDK2","MAP2K1")
DONOR = RESULTS/"glucose_yap_rna_transfer_score.json.gz"
DONOR_SHA = "7155cf5acb7d5f9f446d5e2e74d45a7b136708424751c5daad8135241b6ea7aa"
PLAN = ROOT/"docs/YAP_RNA_INDEPENDENT_PROTOCOL.md"
FREEZE = RESULTS/"yap_native_signed_rna.json.gz"
LIGAND_DOSES={"E":3.12,"INS":1722.}
MINUTES=[0,240,1440,2880,3240]


def depleted_multiplier(surviving_initial, targeted_ratio):
    require(isfinite(surviving_initial) and 0<=surviving_initial<1 and isfinite(targeted_ratio) and targeted_ratio>0,
            "Invalid surviving initial fraction or treated/control fold")
    return min(1.,max(.125,(targeted_ratio-surviving_initial)/(1-surviving_initial)))


def build():
    parent,_=build_research_profile(background(),"flat90-pol2",RESULTS)
    require(sha256(parent.encode()).hexdigest()==PROFILE_DIGESTS["flat90-pol2"],"Changed native parent")
    coordinates=transcription_map(ET.fromstring(parent),GENES)
    document=libsbml.readSBMLFromString(parent)
    model=document.getModel()
    for gene in GENES:
        key="yap_depletion_multiplier_"+gene
        parameter=model.createParameter()
        parameter.setId(key)
        parameter.setUnits("dimensionless")
        parameter.setConstant(True)
        parameter.setValue(1.)
        law=model.getReaction(coordinates[gene][0]).getKineticLaw()
        native=libsbml.formulaToL3String(law.getMath())
        require(law.setMath(libsbml.parseL3Formula(f"({native})*{key}"))==libsbml.LIBSBML_OPERATION_SUCCESS,
                "Cannot set target RNA birth law")
    return libsbml.writeSBMLToString(document),coordinates


def integrate_arm(rhs, conditioned, tol):
    early=solve(rhs,conditioned,MINUTES[:4],tol)
    before_refresh=early.y[:,-1].copy()
    refreshed=before_refresh.copy()
    for key,dose in LIGAND_DOSES.items():
        refreshed[rhs.species.index(key)]=dose
    late=solve(rhs,refreshed,[0.,360.],tol)
    return np.column_stack((early.y,late.y[:,-1]))


def run(export_sbml=None):
    require(sha(DONOR)==DONOR_SHA and read_json(DONOR)["all_four_conditions_concordant"]==list(GENES),
            "Changed cross-intervention enrollment")
    enzo=read_json(DONOR)["cohorts"]
    legacy={g:[enzo["siYAPTAZ_"+str(i)]["genes"][g]["mean_log2"] for i in (1,2)] for g in GENES}
    xml,coordinates=build()
    if export_sbml is not None:
        export_sbml.write_text(xml)
    rhs=ConcentrationRHS(xml,{k:LIGAND_DOSES.get(k,0.) for k in LIGANDS})
    indices={g:rhs.species.index("m_"+g) for g in GENES}
    grades={}
    reference={}
    precision={}
    for grade,tol in (("standard",1e-8),("tight",1e-10)):
        for g in GENES:
            rhs.roadrunner["yap_depletion_multiplier_"+g]=1.
        conditioned=solve(rhs,rhs.initial_state,[0,1440],tol).y[:,-1]
        control=integrate_arm(rhs,conditioned,tol)
        initial_survives={g:conditioned[ix]*exp(-coordinates[g][2]*2880*60)/control[ix,3] for g,ix in indices.items()}
        target={g:depleted_multiplier(initial_survives[g],2**mean(legacy[g])) for g in GENES}
        arms={}
        for name,exponent in (("no_change",0),("half",.5),("full",1)):
            gains={g:f**exponent for g,f in target.items()}
            for g,factor in gains.items():
                rhs.roadrunner["yap_depletion_multiplier_"+g]=factor
            stock=control if name=="no_change" else integrate_arm(rhs,conditioned,tol)
            birth={g:[] for g in GENES}
            for t,col in zip(MINUTES,stock.T):
                rhs(t*60,col)
                for g,(reaction,volume,_) in coordinates.items():
                    birth[g].append(float(rhs.roadrunner[reaction])/volume)
            require(min(min(v) for v in birth.values())>0 and all(stock[ix].min()>0 for ix in indices.values()),
                    "Nonpositive RNA pool or synthesis")
            rna={g:np.log2(stock[ix]/control[ix]).tolist() for g,ix in indices.items()}
            native_changes={}
            for ix,species in enumerate(rhs.species):
                if species.startswith("m_") and species[2:] not in GENES and min(stock[ix,-1],control[ix,-1])>0:
                    delta=log2(stock[ix,-1]/control[ix,-1])
                    if abs(delta)>.01:
                        native_changes[species]=delta
            arms[name]=dict(promoter_factors=gains,RNA_nM={g:stock[ix].tolist() for g,ix in indices.items()},
                            RNA_log2=rna,birth_nM_per_s=birth,other_RNAs_above_0_01_log2_at_54h=native_changes)
            if grade=="standard":
                reference[name]=stock
            else:
                precision[name]=scaled(np,stock,reference[name],1e-9)
        grades[grade]=dict(initial_surviving_fraction_at_48h=initial_survives,arms=arms)
    require(max(precision.values())<=1,"Full-state solver precision failed")
    return dict(model_sha256=sha256(xml.encode()).hexdigest(),parent_sha256=PROFILE_DIGESTS["flat90-pol2"],
                protocol_sha256=sha(PLAN),runner_sha256=sha(Path(__file__)),donor_sha256=DONOR_SHA,
                enrollment=list(GENES),minutes=MINUTES,ligand_nM=LIGAND_DOSES,coordinates=coordinates,
                both_training_KD_log2=legacy,all_state_scaled_error=precision,grades=grades)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--export-sbml",type=Path)
    save(FREEZE,run(cli.parse_args().export_sbml))
