"""Iterate finite glycolysis, CDK2 transcription and native nine-chain translation demand."""
import argparse
from hashlib import sha256
from pathlib import Path

import libsbml
import numpy as np

from fit_erk_rna_response import background, solve
from forecast_gameiro_glucose import BATHS, CLOCK, glucose_boundary, finite
from forecast_yap_native_response import build, FREEZE
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PLAN=ROOT/"docs/PFK_CDK2_COUPLING_PROTOCOL.md"
YAP_SHA="676150ab90624ec8f0bc7a9113a3ba353e9a054d8f783ba12f15ac5de711441e"


def relative_forward_flux(starved, complete):
    a,b=np.asarray(starved,dtype=float),np.asarray(complete,dtype=float)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all() and b.min()>0,
            "Require positive complete forward flux and aligned finite clocks")
    return np.clip(a/b,0.,1.)


def promoter_factor(relative_flux, depleted_gain):
    require(0<depleted_gain<=1 and np.isfinite(relative_flux).all() and
            np.min(relative_flux)>=0 and np.max(relative_flux)<=1,"Invalid RNA bridge domain")
    return depleted_gain + (1-depleted_gain)*relative_flux


class PfkInputRHS(ConcentrationRHS):
    """The time-dependent input remains fixed during each pass over the native equations."""
    input_seconds=None
    input_gain=None

    def __call__(self, time_seconds, concentrations):
        if self.input_seconds is not None:
            factor=float(np.interp(time_seconds,self.input_seconds,self.input_gain))
            self.roadrunner["yap_depletion_multiplier_CDK2"]=factor
        return super().__call__(time_seconds,concentrations)


def run(grade, step):
    require(grade in ("standard","tight") and step in (2.5,5.),"Registered two-grade/two-clock comparison")
    require(sha(FREEZE)==YAP_SHA,"Changed source YAP gain")
    calibration=read_json(FREEZE)
    gain=calibration["grades"]["tight"]["arms"]["full"]["promoter_factors"]["CDK2"]
    source=background()
    parent,_=build_research_profile(source,"flat90-pol2",RESULTS)
    xml,_=build()
    require(sha256(xml.encode()).hexdigest()==calibration["model_sha256"],"Changed two-target native SBML")
    ledger,ledger_sha=finite.load_reference_ledger()
    laws,_,lengths,initial=finite.funding_inputs(parent,ledger,reference_sbml=source,expanded=True)
    docs=[libsbml.readSBMLFromString(i) for i in (parent,xml)]
    for reaction in [law["reaction"] for law in laws.values()]:
        models=[libsbml.formulaToL3String(d.getModel().getReaction(reaction).getKineticLaw().getMath()) for d in docs]
        require(models[0]==models[1],"Changed native chain birth formula: "+reaction)
    tol=1e-9 if grade=="standard" else 1e-11
    ligands={"E":31.2,"INS":1722.}
    track=PfkInputRHS(xml,{l:ligands.get(l,0.) for l in LIGANDS})
    conditioned=solve(track,track.initial_state,[0,1440],tol).y[:,-1]
    for l,dose in ligands.items():
        conditioned[track.species.index(l)]=dose
    grid=np.arange(0.,360.+step/2,step)
    own_RNA=track.species.index("m_CDK2")
    ix=[int(t/step) for t in CLOCK]
    parameters=finite.core.nominal_parameters()
    def metabolic(signal,starved):
        stock=glucose_boundary(initial[grade],list(finite.NAMES),BATHS["no_glucose" if starved else "complete"])
        values,diag=finite.funding_simulation(signal,track.species,laws,lengths,stock,grade,True,minutes=grid,
                                             max_minutes=360.,zero_glucose_solver=starved)
        pfk=np.array([finite.core.rates(dict(zip(finite.core.STATE_NAMES,map(float,column[:27]))),parameters)["PFKP"]
                      for column in values.T])
        return values,diag,pfk

    baseline=solve(track,conditioned,grid,tol,dense=True)
    control,control_diag,control_pfk=metabolic(baseline,False)
    uncoupled,_,starved_pfk=metabolic(baseline,True)
    input_fraction=relative_forward_flux(starved_pfk,control_pfk)
    residuals=[]
    for iteration in range(1,7):
        track.input_seconds=60.*grid
        track.input_gain=promoter_factor(input_fraction,gain)
        modified=solve(track,conditioned,grid,tol,dense=True)
        stock,diag,recomputed=metabolic(modified,True)
        next_fraction=relative_forward_flux(recomputed,control_pfk)
        residuals.append(float(np.max(abs(next_fraction-input_fraction))))
        if iteration>=2 and residuals[-1]<=1e-5:
            break
        input_fraction=next_fraction
    require(iteration>=2 and residuals[-1]<=1e-5,"PFK/translation exchange failed to converge")
    require(modified.y[own_RNA].min()>0 and baseline.y[own_RNA].min()>0,"Unmeasurable CDK2 pool")
    chain_ratios={}
    for i,g in enumerate(laws,28):
        require(control[i,1:].min()>0,"Complete chain meter missing")
        chain_ratios[g]=(stock[i,ix[1:]]/control[i,ix[1:]]).tolist()
    concentrations={g:modified.y[track.species.index(g),ix].tolist() for g in ("m_CDK2","m_MAP2K1","m_MYC","m_DUSP6")}
    # Only CDK2 is coupled to PFK; indirect changes can travel through the native network.
    return dict(grade=grade,coupling_step_minutes=step,report_minutes=CLOCK,ledger_sha256=ledger_sha,
                registration_sha256=sha(PLAN),historical_yap_calibration_sha256=YAP_SHA,model_sha256=calibration["model_sha256"],
                CDK2_depleted_multiplier=gain,iteration_max_fraction_changes=residuals,
                relative_forward_PFKP_flux=next_fraction[ix].tolist(),control_PFKP_M_per_min=control_pfk[ix].tolist(),
                treated_PFKP_M_per_min=recomputed[ix].tolist(),promoter_multiplier=track.input_gain[ix].tolist(),
                CDK2_RNA_log2=np.log2(modified.y[own_RNA,ix]/baseline.y[own_RNA,ix]).tolist(),
                RNA_nM=concentrations,all_chain_mol_ratios=chain_ratios,
                fixed_point_versus_native_chain_mol={g:(stock[i,ix]-uncoupled[i,ix]).tolist()
                                                    for i,g in enumerate(laws,28)},
                all_state_report=modified.y[:,ix].tolist(),finite_report=stock[:,ix].tolist(),
                finite_control_audit=control_diag,finite_treated_audit=diag)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--grade",choices=["standard","tight"],required=True)
    cli.add_argument("--step",type=float,choices=[2.5,5.],required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    save(args.output,run(args.grade,args.step))
