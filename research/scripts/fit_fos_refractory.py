"""Calibrate two optional FOS promoter rates on three disclosed GSE69822 times."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vhcell.dusp6_feedback import build_feedback_sbml
from vhcell.dusp6_memory import Dusp6Memory
from vhcell.fos_refractory import AVAILABLE, FosRefractory, build_fos_sbml
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS, integrate_sparse

MINUTES = np.array([0, 15, 40, 90, 180, 300])
FIT = np.array([1, 3, 5])
INTERPOLATION = np.array([2, 4])
STOCKS = [AVAILABLE, "m_FOS", "pcFos_cJun", "ag_FOS", "ppERKnuc", "pRSKnuc"]


def solve(rhs, silencing, recovery, tolerance):
    # RoadRunner's constant global parameters are mutable between experiments.
    # integrate_sparse always starts at the recorded complete initial state.
    rhs.roadrunner["fos_silencing_rate"] = float(silencing)
    rhs.roadrunner["fos_recovery_rate"] = float(recovery)
    simulation = integrate_sparse(rhs, MINUTES * 60., relative_tolerance=tolerance,
                                  absolute_tolerance=1e-12, jacobian_mode="fixed")
    trajectory = simulation["trajectory"]
    if not simulation["success"] or not simulation["all_finite"] or not np.array_equal(trajectory[:, 0], MINUTES * 60.):
        raise ValueError("Incomplete FOS integration")
    stocks = {name: trajectory[:, simulation["columns"].index(name)] for name in STOCKS}
    if np.any(stocks[AVAILABLE] < -1e-9) or np.any(stocks[AVAILABLE] > 1. + 1e-8) or np.any(stocks["m_FOS"] <= 0):
        raise ValueError("Promoter or RNA abundance outside its allowed range")
    return stocks["m_FOS"] / stocks["m_FOS"][0], stocks, trajectory[:, 1:]


def scores(fold, observed):
    errors = np.log2(fold / observed)
    return {name: float(np.mean(np.abs(errors[rows]))) for name, rows in
            [("calibration_mae_log2", FIT), ("interpolation_mae_log2", INTERPOLATION),
             ("all_postbaseline_mae_log2", np.arange(1, len(MINUTES)))]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ablation-only", action="store_true",
                        help="Refit silencing with recovery fixed at zero")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    score_path = ROOT / "results/gse69822_regulated_rna_score.json"
    inventory = json.loads(score_path.read_bytes())
    if not np.array_equal(inventory["minutes"], MINUTES):
        raise ValueError("Unexpected sampling times")
    observed = np.asarray(inventory["genes"]["FOS"]["fold"])
    source = (ROOT / "data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml").read_text()
    dusp6_settings = json.loads((ROOT / "results/dusp6_memory_candidate.json").read_text())["parameters"]
    parent = build_feedback_sbml(source, Dusp6Memory(**dusp6_settings))
    variant = build_fos_sbml(parent, FosRefractory(0.003, 0.0001))
    rhs = ConcentrationRHS(variant, {name: 1.56 if name == "E" else 0. for name in LIGANDS})

    if args.ablation_only:
        def irreversible_loss(log_rate):
            folds, _, _ = solve(rhs, np.exp(log_rate), 0., tolerance=3e-7)
            errors = np.log2(folds[FIT] / observed[FIT])
            return float(errors @ errors)

        bracket = (np.log(1e-7), np.log(0.03))
        optimum = minimize_scalar(irreversible_loss, bounds=bracket, method="bounded",
                                  options={"xatol": 1e-4})
        if not optimum.success:
            raise ValueError("Recovery-free FOS ablation failed")
        silencing = float(np.exp(optimum.x))
        folds, _, _ = solve(rhs, silencing, 0., 1e-9)
        ablation = {"method": "Refit the silencing rate with recovery fixed at exactly zero",
                    "fit_minutes": MINUTES[FIT].tolist(), "minutes": MINUTES.tolist(),
                    "training_scores_input_sha256": sha256(score_path.read_bytes()).hexdigest(),
                    "parameters": asdict(FosRefractory(silencing, 0.)), "fold": folds.tolist(),
                    "residual_ss_log2": float(optimum.fun), **scores(folds, observed)}
        with args.out.open("x") as stream:
            json.dump(ablation, stream, indent=2, allow_nan=False)
            stream.write("\n")
        return

    def residual(log_rates):
        fold, _, _ = solve(rhs, *np.exp(log_rates), tolerance=3e-7)
        print("fit", np.exp(log_rates).tolist(), fold[FIT].tolist(), flush=True)
        return np.log2(fold[FIT] / observed[FIT])

    bounds = [(np.log(1e-7), np.log(0.03))] * 2
    # Threshold crossings inside the living feedback loop can make a local
    # finite-difference gradient unreliable. Compare two direct-search basins.
    def loss(log_rates):
        errors = residual(log_rates)
        return float(errors @ errors)

    tries = []
    for start in ([0.003, 0.0001], [0.0008, 0.00001]):
        optimum = minimize(loss, np.log(start), method="Nelder-Mead", bounds=bounds,
                           options={"xatol": 0.002, "fatol": 1e-5, "maxiter": 180})
        tries.append(optimum)
    converged = [fit for fit in tries if fit.success]
    if not converged:
        raise RuntimeError("Neither FOS calibration start converged")
    best = min(converged, key=lambda fit: fit.fun)
    # Slopes are descriptive local sensitivities of the three fitted RNA
    # responses, with respect to log rates. They are not confidence intervals.
    delta = 0.002
    jacobian = np.column_stack([(residual(best.x + offset) - residual(best.x - offset)) / (2 * delta)
                               for offset in delta * np.eye(2)])
    silencing, recovery = np.exp(best.x)
    settings = FosRefractory(float(silencing), float(recovery))
    fitted_sbml = build_fos_sbml(parent, settings)
    coarse, _, states = solve(rhs, silencing, recovery, 1e-7)
    fold, stocks, tight_states = solve(rhs, silencing, recovery, 1e-9)
    precision = float(np.max(np.abs(states - tight_states) /
                      (1e-9 + 1e-5 * np.maximum(np.abs(states), np.abs(tight_states)))))
    fold_error = float(np.max(np.abs(np.log2(coarse / fold))))
    if precision > 1 or fold_error > 0.001:
        raise ValueError(f"Full-state or RNA precision failure: {precision}, {fold_error}")
    original, _, _ = solve(rhs, 0., recovery, 1e-9)
    previous = json.loads((ROOT / "results/gse69822_regulated_rna_forecasts.json").read_text())
    frozen = np.asarray(next(row for row in previous["genes"] if row["gene"] == "FOS")["revised_fold"])
    if not np.allclose(original, frozen, rtol=1e-6, atol=1e-9):
        raise ValueError("Silencing ablation disagrees with the previously recorded parent")
    no_recovery, _, _ = solve(rhs, silencing, 0, 1e-9)
    # Exactly match the model's pulse/vehicle definition; all other stocks carry over.
    rhs.initial_state[rhs.species.index("E")] = 0.
    vehicle_fold, vehicle_stocks, _ = solve(rhs, silencing, recovery, 1e-9)
    benchmarks = {"fitted_promoter": fold, "parent_and_no_silencing": original,
                  "no_recovery_fixed_silencing": no_recovery, "no_change": np.ones(len(MINUTES)),
                  "one_step_persistence_observes_previous_sample": np.r_[observed[0], observed[:-1]]}
    report = {
        "protocol": "Two-rate living FOS promoter calibration on previously examined GSE69822 WT MCF10A at 1.56 nM EGF",
        "minutes": MINUTES.tolist(), "fit_minutes": MINUTES[FIT].tolist(),
        "retrospective_interpolation_minutes": MINUTES[INTERPOLATION].tolist(),
        "objective": "Unweighted squared log2-fold errors at fit minutes; t0 fixed native stock; no recovery/decay/protein observations fitted",
        "observed_fold": observed.tolist(), "parameters": asdict(settings),
        "parent_sbml_sha256": sha256(parent.encode()).hexdigest(),
        "fitted_sbml_sha256": sha256(fitted_sbml.encode()).hexdigest(),
        "training_scores_input_sha256": sha256(score_path.read_bytes()).hexdigest(),
        "search_bounds_per_second": [1e-7, 0.03],
        "multiple_starts": [{"solution_per_second": np.exp(fit.x).tolist(), "residual_ss_log2": float(fit.fun),
                             "n_function_evaluations": fit.nfev, "converged": bool(fit.success),
                             "status": str(fit.message)}
                            for fit in tries],
        "calibration_jacobian_singular_values_wrt_log_rates": np.linalg.svd(jacobian, compute_uv=False).tolist(),
        "comparison": {label: {"fold": value.tolist(), **scores(value, observed)} for label, value in benchmarks.items()},
        "pulse_stocks_nM": {name: stock.tolist() for name, stock in stocks.items()},
        "vehicle_rna_fold": vehicle_fold.tolist(), "vehicle_available_fraction": vehicle_stocks[AVAILABLE].tolist(),
        "floating_states": len(rhs.species), "full_state_normalized_precision_error": precision,
        "max_precision_difference_log2_rna": fold_error,
    }
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
