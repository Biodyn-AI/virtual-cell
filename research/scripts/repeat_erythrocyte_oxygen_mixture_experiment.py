"""Qualify the preregistered mixture in Boston and eICU without opening receiving outcomes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_erythrocyte_oxygen_binding import binding, posterior
from repeat_erythrocyte_oxygen_experiment import (
    features,
    historical_frame,
    inputs,
    objective,
    patient_weights,
    split_folds,
)
from repeat_erythrocyte_oxygen_mixture import (
    CURVES,
    LatentField,
    conditional_fit,
    latent_field,
    mixture_forecast,
    observation_mass,
)
from repeat_erythrocyte_oxygen_reliability import reliability_curve
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ARMS = (
    "primary",
    "equal_prior",
    "no_curve_evidence",
    "no_process_evidence",
    "drop_affinity",
    "drop_offset",
    "mean",
)
PANELS = ("Boston", "eICU", "eICU_optical_context")


def prior_leaders(frame, train, test):
    current, reference, reading = inputs(frame)
    cur, ref, obs = current[test], reference[test], reading[test]
    base = binding(current, "dash")
    weights = patient_weights(frame.loc[train])
    xx, _ = features(frame)
    scale = StandardScaler().fit(xx[train], sample_weight=weights)
    x, q = scale.transform(xx[train]), scale.transform(xx[test])
    estimators = {
        "empirical/rbf/dash_residual": KernelRidge(
            alpha=0.6, kernel="rbf", gamma=0.015
        ),
        "empirical/ridge/dash_residual": Ridge(alpha=15),
    }
    out = {}
    residual = frame.so2.to_numpy()[train] - base[train]
    for name, estimator in estimators.items():
        estimator.fit(x, residual, sample_weight=weights)
        out[name] = np.clip(base[test] + estimator.predict(q), 0, 100)
    out["offset/kelman/0.5"] = np.clip(
        binding(cur, "kelman") + 0.5 * (obs - binding(ref, "kelman")), 0, 100
    )
    out["binding_posterior/severinghaus/sd0.15/noise1.0/robust1"] = posterior(
        cur, ref, obs, "severinghaus", 0.15, 1, True
    )
    out["reliable/dash/sd0.15/pressure0.12/noise0.75/retention1.0"] = reliability_curve(
        cur, ref, obs, "dash", 0.15, 0.12, 0.75, 1
    )
    return out


def paired_uncertainty(frame, scores, nominees):
    # Draw once per person within each cohort. Sampling eICU participants jointly
    # retains dependence with the overlapping optical-context subgroup.
    random = np.random.default_rng(6207)
    values = {}
    cohorts = {}
    for cohort in ("Boston", "eICU"):
        is_cohort = frame.cohort == cohort
        cuts = {cohort: is_cohort}
        if cohort == "eICU":
            cuts["eICU_optical_context"] = (
                is_cohort & frame.coox_panel & frame.ref_coox_panel
            )
        people = sorted(frame.loc[is_cohort, "person"].unique())
        sample = random.integers(len(people), size=(4000, len(people)))
        for panel, cut in cuts.items():
            participant = (
                scores[cut].groupby(frame.loc[cut, "person"]).mean().reindex(people)
            )
            cohorts[panel] = {
                "people": int(participant.notna().any(axis=1).sum()),
                "specimens": int(cut.sum()),
            }
            values[panel] = {
                k: np.nanmean(participant[k].to_numpy()[sample], axis=1) for k in scores
            }
    values["three_panel_mean"] = {
        k: np.mean([values[p][k] for p in PANELS], axis=0) for k in scores
    }
    comparisons = {}
    for panel, best in nominees.items():
        comparisons[panel] = {}
        for arm in ARMS:
            diff = values[panel][best] - values[panel][arm]
            comparisons[panel][arm] = {
                "rival": best,
                "interval": np.quantile(diff, [0.025, 0.975]).tolist(),
            }
        for arm in ARMS[1:]:
            difference = values[panel][arm] - values[panel]["primary"]
            comparisons[panel]["primary_gain_over_" + arm] = np.quantile(
                difference, [0.025, 0.975]
            ).tolist()
    return cohorts, comparisons


def experiment(raw, prior_scores, destination):
    frame = historical_frame(
        pd.read_csv(raw, dtype={"person": str, "original": str}), "conditional"
    )
    history = json.loads(prior_scores.read_text())["full_scores"]
    y = frame.so2.to_numpy(float)
    whole = latent_field(*inputs(frame))
    joint = (
        whole.reference_mass * observation_mass(y[:, None, None], whole.center)
    ).sum(2)
    designs = {
        "patient_folds": split_folds(frame),
        "whole_cohorts": frame.cohort.to_numpy(),
    }
    reports = {}
    forecast_file = {"ids": frame.id.to_numpy(str)}
    for scheme, roles in designs.items():
        forecasts, fits = {}, {}
        for role in np.unique(roles):
            test = roles == role
            train = ~test
            prior, fit = conditional_fit(
                whole.evidence[train], joint[train], patient_weights(frame.loc[train])
            )
            fits[str(role)] = dict(
                fit,
                component_weights=prior.tolist(),
                training_people=int(
                    frame.loc[train].groupby(["cohort", "person"]).ngroups
                ),
            )
            field = LatentField(
                whole.center[test], whole.reference_mass[test], whole.evidence[test]
            )
            issued = {arm: mixture_forecast(field, prior, arm) for arm in ARMS}
            issued.update(prior_leaders(frame, train, test))
            for method, pred in issued.items():
                forecasts.setdefault(method, np.empty(len(y)))[test] = pred
        field = pd.DataFrame(forecasts)
        absolute = field.sub(y, axis=0).abs()
        panels = objective(frame, absolute.to_numpy(), "conditional")
        scores = {
            method: {k: float(v[i]) for k, v in panels.items()}
            for i, method in enumerate(field)
        }
        for method, observed in scores.items():
            if method in history[scheme]:
                for panel in PANELS:
                    if not np.isclose(
                        observed[panel],
                        history[scheme][method][panel],
                        rtol=0,
                        atol=1e-8,
                    ):
                        raise ValueError(
                            f"Original numerical reproduction failed: {scheme}, {method}, {panel}"
                        )
        leaders = {
            panel: min(history[scheme], key=lambda k: (history[scheme][k][panel], k))
            for panel in PANELS
        }
        leaders["three_panel_mean"] = min(
            history[scheme],
            key=lambda k: (np.mean(list(history[scheme][k].values())), k),
        )
        cohorts, paired = paired_uncertainty(frame, absolute, leaders)
        for panels in scores.values():
            panels["three_panel_mean"] = float(np.mean(list(panels.values())))
        reports[scheme] = {
            "panels": cohorts,
            "fits": fits,
            "scores": scores,
            "rivals": leaders,
            "paired_gain_intervals": paired,
        }
        forecast_file[scheme + "_methods"] = np.asarray(field.columns, dtype=str)
        forecast_file[scheme] = field.to_numpy()
    comparisons = []
    for scheme, panels in (
        ("patient_folds", ("three_panel_mean",)),
        ("whole_cohorts", PANELS),
    ):
        scope = reports[scheme]
        for panel in panels:
            rival = scope["rivals"][panel]
            gain = scope["scores"][rival][panel] - scope["scores"]["primary"][panel]
            comparisons.append(
                {
                    "design": scheme,
                    "panel": panel,
                    "rival": rival,
                    "gain_pp": gain,
                    "interval": scope["paired_gain_intervals"][panel]["primary"][
                        "interval"
                    ],
                }
            )
    evidence = {
        "historical_people_only": True,
        "prior_field_size": len(history["patient_folds"]),
        "curves": CURVES,
        "processes_per_curve": ["fixed", "affinity", "offset"],
        "comparisons": comparisons,
        "qualified": all(c["gain_pp"] > 0 for c in comparisons),
        "reports": reports,
    }
    destination.mkdir(parents=True, exist_ok=True)
    evidence["inputs_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (raw, prior_scores, destination / "PROTOCOL.md")
    }
    np.savez_compressed(destination / "historical_predictions.npz", **forecast_file)
    (destination / "historical_scores.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("observations", "prior_scores", "destination"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    experiment(args.observations, args.prior_scores, args.destination)
