"""Transfer the frozen Harvard dose mapping to drug washout and p21-null trajectories."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from lineage_clock import load, save
from rb_conditioned import PARENT
from rb_external_min import fields
from rb_growth_gate_native import retention
from rb_independent_division import digest
from rb_independent_native import knockout_state
from rb_phase import RB, exchange
from rb_response_model import KI_UM, apparent_dose, signal_floor
from rb_response_score import FIT_SHA, MIN_SHA, fluorescence_summary, transfer_floor

SCORES_SHA="c97aefbedb85eefba16cbeffc60b0be55d82b4fce803b0cac6635e526944a7a7"


def recover_by_analog(drug,analog,release):
    if not 0<analog<1 or not min(drug,release)>0:
        raise ValueError("A partially arrested reference and positive signals are required")
    return 1.-(1.-drug)*(1.-release)/(1.-analog)


def simulate(sbml,fit_path,acute=False):
    import libsbml
    from fit_erk_rna_response import solve
    from forecast_ccne2_medium_release import cdk_rate
    from vhcell.preincubation import add_ligand_bolus
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    xml=gzip.decompress(sbml.read_bytes())
    if hashlib.sha256(xml).hexdigest()!=PARENT or digest(fit_path)!=FIT_SHA:
        raise ValueError("Unexpected SBML or calibration")
    fit=load(fit_path)
    parameters=fit["all_doses"]["parameters"]
    doc=libsbml.readSBMLFromString(xml.decode())
    model=doc.getModel()
    if (libsbml.formulaToL3String(model.getReaction("vTL26").getKineticLaw().getMath())
            != "k28_1 * m_CDKN1A * Cytoplasm"):
        raise ValueError("Cannot identify the p21 translation law")
    k320=cdk_rate(model)
    out={}
    protocols=(("fed_1h",1.),("withdraw8_1h",1.)) if acute else (("WT_1uM",1.),("WT_3uM",3.),("p21null_3uM",3.))
    for genotype,dose in protocols:
        cell=ConcentrationRHS(xml.decode(),{k:0. for k in LIGANDS})
        start=cell.initial_state.copy()
        ko=(genotype=="p21null_3uM")
        if ko:
            cell.roadrunner["k28_1"]=0.
            start=knockout_state(cell.species,start)
        ids=[cell.species.index(s) for s in RB]
        null_ids=[cell.species.index(s) for s in ("p21","Mdp21","Mep21","Map21","Mbp21")]
        def feed(state):
            state=add_ligand_bolus(cell.species,exchange(cell,state),"E",3.12)
            return add_ligand_bolus(cell.species,state,"INS",10000/5.808)
        def advance(state,hours):
            traj=solve(cell,state,np.asarray(hours)*60,1e-8)
            if not traj.success or (ko and np.max(abs(traj.y[null_ids]))>1e-10):
                raise ValueError("Invalid prepared or drug-exposed state")
            return traj.y
        prepared=advance(feed(start),[0,48])[:,-1]
        start=feed(prepared)
        if genotype=="withdraw8_1h":
            start=exchange(cell,advance(exchange(cell,prepared),[0,8])[:,-1])
        def trajectory(concentration):
            cell.roadrunner["k320_1"]=k320*retention(concentration)
            if acute:
                return advance(start,[0,1])[ids,-1:]
            pulse=advance(start,[0,48])[:,-1]
            cell.roadrunner["k320_1"]=k320
            wash=advance(feed(pulse),[0,6,12,24])
            return np.column_stack((pulse[ids],wash[ids,1:]))
        vehicle=trajectory(0.)
        curves={}
        for method,p in parameters.items():
            if not method.startswith("native"):
                continue
            scale=10**p.get("log_scale",0.)
            effective=KI_UM*(dose*scale/KI_UM)**p.get("slope",1.)
            effective=apparent_dose(effective,p.get("bypass",0.))
            treated=trajectory(effective)
            mono={"native_mono":1/14,"native_two_mono":2/14}.get(method,0.)
            def epitope(states):
                return states[2]+mono*(states[1]+states[4])
            latent=epitope(treated)/epitope(vehicle)
            floor=fit["vehicle_quantiles"]["0.05"] if method.endswith("vehicle_floor") else p.get("floor",0.)
            curves[method]={"effective_dose":float(effective),"floor":floor,
                            "log2_pRB_over_vehicle":np.log2(signal_floor(latent,floor)).tolist()}
            if acute:
                fraction=latent*vehicle.sum(axis=0)/treated.sum(axis=0)
                curves[method]["pRB_fraction_log2_over_vehicle"]=float(np.log2(signal_floor(fraction[0],floor)))
        out[genotype]=curves
    return dict(protocols=out,times=(["pulse1"] if acute else ["pulse48","wash6","wash12","wash24"]),fit_sha256=FIT_SHA,
                parent_model_sha256=PARENT)


def score(forecast,expected,prior,min_raw):
    if digest(forecast)!=expected or digest(prior/"rb_response_scores.json.gz")!=SCORES_SHA:
        raise ValueError("Unexpected prospective forecasts or older held outcomes")
    early=load(prior/"rb_response_scores.json.gz")
    fit=load(prior/"rb_response_frozen.json.gz")
    if digest(prior/"rb_response_frozen.json.gz")!=FIT_SHA:
        raise ValueError("Unexpected cross-study calibration")
    curves=load(forecast)["protocols"]
    obs=early["min_wild_type"]["observations"]
    for source,label,section in (("min","SerumStarvationRelease","release"),
                                 ("inhibitors","MekiRelease","MekiRelease"),("inhibitors","CDK46iRelease","CDK46iRelease")):
        receipt=prior/f"rb_external_{source}_scores.json"
        if digest(receipt)!=MIN_SHA[source]:
            raise ValueError("Unexpected source inventory")
        key="field_sha256" if source=="min" else "raw_field_sha256"
        known=json.loads(receipt.read_bytes())[key][section]
        wells,hashes=fields(min_raw/label)
        if hashes!=known:
            raise ValueError("Release acquisition identity changed")
        obs[label]=fluorescence_summary({w:np.exp2(np.concatenate(v)) for w,v in wells.items()})
    rel={k:v["mean_well_median"]/obs["DMSO"]["mean_well_median"] for k,v in obs.items()}
    release={}
    for m,p in curves["WT_1uM"].items():
        pred=p["log2_pRB_over_vehicle"][-1]
        release[m]=pred
        if p["floor"]:
            floor=obs["DMSO"]["quantiles_over_median"]["0.05"]*p["floor"]/fit["vehicle_quantiles"]["0.05"]
            release[m+"_vehicle_adjusted"]=transfer_floor(pred,p["floor"],floor)
    release.update(complete_recovery=0.,observed_pulse_persistence=float(np.log2(rel["CDK46i"])))
    hill=2**early["min_wild_type"]["forecasts"]["hill_vehicle_floor_target_q0.05"]
    for arm,washed in (("MEKi","MekiRelease"),("withdrawal","SerumStarvationRelease")):
        release[arm+"_release"]=float(np.log2(rel[washed]))
        for name,pulse in (("measured",rel["CDK46i"]),("hill",hill)):
            release[arm+"_correction_"+name]=float(np.log2(recover_by_analog(pulse,rel[arm],rel[washed])))
    observed=float(np.log2(rel["CDK46iRelease"]))
    corn=early["cornwell_p21_null"]
    corntarget=corn["observed_log2"]["CDK46i"]
    cornwell={}
    for genotype in ("WT_3uM","p21null_3uM"):
        pred={}
        for m,p in curves[genotype].items():
            raw=p["log2_pRB_over_vehicle"][0]
            pred[m]=raw
            if p["floor"]:
                q=corn["observations"]["DMSO"]["quantiles_over_median"]["0.05"]
                pred[m+"_vehicle_adjusted"]=transfer_floor(raw,p["floor"],q*p["floor"]/fit["vehicle_quantiles"]["0.05"])
        cornwell[genotype]=dict(predictions=pred,abs_error_log2={k:abs(v-corntarget) for k,v in pred.items()})
    return dict(forecast_sha256=expected,min_release=dict(observed_log2=observed,observations=obs,
                forecasts=release,abs_error_log2={k:abs(v-observed) for k,v in release.items()}),
                cornwell_pulse=dict(observed_log2=corntarget,models=cornwell))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="stage",required=True)
    for stage,keys in (("freeze",("sbml","fit","output")),("score",("forecast","prior","min","output"))):
        s=sub.add_parser(stage)
        for key in keys:
            s.add_argument(key,type=Path)
        if stage=="score":
            s.add_argument("--sha256",required=True)
        else:
            s.add_argument("--acute",action="store_true",help="One-hour fraction of RB phosphorylated")
    a=cli.parse_args()
    if a.stage=="freeze":
        save(a.output,simulate(a.sbml,a.fit,a.acute))
    else:
        save(a.output,score(a.forecast,a.sha256,a.prior,a.min))
