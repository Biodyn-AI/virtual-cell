"""Validate the numerical agreement and the previously observed CDK2 RNA response."""
import numpy as np

from score_flat90_transfer import RESULTS, read_json, require, save, sha
from simulate_pfk_cdk2_coupling import PLAN, CLOCK, finite


def interpolation_errors(coarse, fine):
    genes=set(coarse["all_chain_mol_ratios"])
    require(genes==set(fine["all_chain_mol_ratios"]),"Changed chain roster between coupling meshes")
    rna=np.asarray(coarse["CDK2_RNA_log2"])-fine["CDK2_RNA_log2"]
    chains=[max(abs(np.asarray(coarse["all_chain_mol_ratios"][g])-fine["all_chain_mol_ratios"][g])) for g in genes]
    return dict(max_CDK2_log2=float(max(abs(rna))),max_chain_ratio=float(max(chains)))


def run():
    files={k:RESULTS/("pfk_cdk2_"+k+".json.gz") for k in ("standard_5","tight_5","tight_2_5")}
    rows={k:read_json(f) for k,f in files.items()}
    require(all(r["report_minutes"]==CLOCK and r["registration_sha256"]==sha(PLAN) and
                len(r["iteration_max_fraction_changes"])>=2 and r["iteration_max_fraction_changes"][-1]<=1e-5
                for r in rows.values()),"Incomplete or changed fixed-point computation")
    a=rows["standard_5"]
    b=rows["tight_5"]
    accuracy={"signaling":finite.energy.scaled(np,np.array(a["all_state_report"]),np.array(b["all_state_report"]),1e-9)}
    for label,sl,floor in (("metabolic_stocks",slice(0,28),1e-10),("chain_meters",slice(28,None),1e-26)):
        accuracy[label]=finite.energy.scaled(np,np.array(a["finite_report"])[sl],np.array(b["finite_report"])[sl],floor)
    require(max(accuracy.values())<=1,"Solver-grade comparison failed for equal coupling clocks")
    refined=rows["tight_2_5"]
    errors=interpolation_errors(b,refined)
    require(errors["max_CDK2_log2"]<.005 and errors["max_chain_ratio"]<.001,"Coupling-grid sensitivity exceeded bounds")
    donor=RESULTS/"glucose_yap_rna_transfer_freeze.json.gz"
    historical=read_json(donor)["development"]["CDK2"]["replicate_log2"]
    y=refined["CDK2_RNA_log2"][CLOCK.index(240)]
    return dict(protocol_sha256=sha(PLAN),simulations_sha256={k:sha(p) for k,p in files.items()},
                all_state_solver_grade_scaled_error=accuracy,mesh_sensitivity=errors,
                development_source_sha256=sha(donor),development_four_hour_CDK2_log2=historical,
                coupled_four_hour_CDK2_log2=y,retrospective_MAE_by_arm={
                    "constant":float(np.mean(abs(np.asarray(historical)))),
                    "PFK_CDK2":float(np.mean(abs(np.asarray(historical)-y)))},
                fixed_point_residuals={k:r["iteration_max_fraction_changes"] for k,r in rows.items()},
                maximum_conservation_drift_M=max(pool["max_abs_drift_M"] for r in rows.values()
                    for label in ("finite_control_audit","finite_treated_audit") for pool in r[label]["conservation"].values()),
                refined_chain_ratio_at_6h={g:curve[-1] for g,curve in refined["all_chain_mol_ratios"].items()})


if __name__=="__main__":
    save(RESULTS/"pfk_cdk2_coupling_review.json.gz",run())
