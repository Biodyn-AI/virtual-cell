"""Patient-weighted historical selection and sealed numerical oxygen-equilibrium forecasts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_erythrocyte_oxygen_binding import binding, field
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

GASES = ["po2_37", "pco2", "ph"]
REFERENCE = ["ref_" + k for k in GASES]


def historical_frame(observed, domain):
    observations = observed.copy()
    observations["id"] = observations.cohort + "/" + observations.original.astype(str)
    groups = []
    for (cohort, person), d in observations.groupby(["cohort", "person"], dropna=False):
        if pd.isna(person) or person == "":
            continue
        d = d.assign(sort_clock=pd.to_numeric(d.clock) if cohort == "eICU" else d.clock)
        d = d.sort_values(["sort_clock", "id"])
        if len(d) < 2:
            continue
        prior = d.iloc[0]
        block = d.iloc[1:].copy()
        for name in [*GASES, "id", "so2", "coox_panel"]:
            block["ref_" + name] = prior[name]
        groups.append(block)
    if domain == "conditional":
        return pd.concat(groups, ignore_index=True)
    # Anonymous Amsterdam observations remain separate rows. Population validation
    # holds out that whole laboratory, as the individual linkage was not published.
    observations["person"] = observations.person.fillna("").replace(
        "", "Amsterdam_anonymous"
    )
    return observations.reset_index(drop=True)


def receiving_frame(source, domain):
    rows = pd.read_csv(source / "roster.csv", dtype={"person": str})
    measured = pd.read_csv(source / "references.csv").set_index("id").measured_so2
    table = rows[rows.role != "reference"].copy()
    if domain == "conditional":
        table = table[table.role != "unpaired"].copy()
        index = rows.set_index("id")
        for key in [*GASES, "po2", "temperature"]:
            table["ref_" + key] = table.role.map(index[key])
        table["ref_so2"] = table.role.map(measured)
        if table.ref_so2.isna().any():
            raise ValueError(
                "Missing physical reference needs registered population fallback"
            )
    return table.reset_index(drop=True)


def inputs(frame):
    current = frame[GASES].to_numpy(float)
    ref = frame[REFERENCE].to_numpy(float) if "ref_so2" in frame else None
    measured = frame.ref_so2.to_numpy(float) if ref is not None else None
    return current, ref, measured


def features(frame):
    current, ref, measured = inputs(frame)
    base = binding(current, "dash")
    # Smooth bounded residuals can vary with effective oxygen pressure and pH.
    x = np.log(current[:, 0] / 55)
    slope = base * (100 - base) / 2500
    smooth = np.column_stack(
        [
            np.ones(len(frame)),
            slope,
            slope * x,
            (100 - base) / 100,
            np.tanh(x),
            np.tanh((current[:, 2] - 7.4) * 3) * slope,
            np.tanh(np.log(current[:, 1] / 40)) * slope,
        ]
    )
    common = [current, np.log(current[:, :2]), smooth, base[:, None]]
    if ref is not None:
        baseline = binding(ref, "dash")
        delta = (measured - baseline) / 10
        dslope = baseline * (100 - baseline) / 2500
        transfer = np.column_stack(
            [
                np.tanh(delta),
                dslope * np.tanh(delta),
                slope * np.tanh(delta),
                slope * dslope * np.tanh(delta),
                np.tanh((current[:, 0] - ref[:, 0]) / 50),
                np.abs(np.log(current[:, 0] / ref[:, 0])) * np.tanh(delta),
            ]
        )
        smooth = np.column_stack([smooth, transfer])
        common.extend(
            [ref, np.log(ref[:, :2]), measured[:, None], baseline[:, None], transfer]
        )
    return np.column_stack(common), smooth


def patient_weights(frame):
    group = frame.cohort.astype(str) + "/" + frame.person.astype(str)
    weights = 1 / group.map(group.value_counts()).to_numpy(float)
    # The unlinked Amsterdam study has 68 physically distinct patients, but the
    # exact anonymous row-to-person map was not deposited.
    weights = np.where(frame.cohort == "Amsterdam", 1.0, weights)
    return weights / weights.mean()


def matrices(frame):
    current, ref, measured = inputs(frame)
    bank = field(current, ref, measured)
    return list(bank), np.asarray(list(bank.values())).T


def fitted(train, test, train_fixed, test_fixed, names):
    x, basis = features(train)
    q, query_basis = features(test)
    y = train.so2.to_numpy(float)
    w = patient_weights(train)
    scale = StandardScaler().fit(x, sample_weight=w)
    x = scale.transform(x)
    q = scale.transform(q)
    out = {}
    chosen = [
        i
        for i, n in enumerate(names)
        if n.startswith(("published/", "binding_posterior/"))
    ]
    for strength in (2.0, 20.0, 150.0):
        # Shared multi-output solve keeps matching corrections for all candidates.
        weights = Ridge(alpha=strength, fit_intercept=False).fit(
            basis, y[:, None] - train_fixed[:, chosen], sample_weight=w
        )
        preds = test_fixed[:, chosen] + weights.predict(query_basis)
        for forecast, i in zip(preds.T, chosen, strict=True):
            out[f"smooth/{strength}/{names[i]}"] = np.clip(forecast, 0, 100)
    dash = names.index("published/dash")
    for mode in ("direct", "dash_residual"):
        target = y if mode == "direct" else y - train_fixed[:, dash]
        offset = 0 if mode == "direct" else test_fixed[:, dash]
        estimators = {
            "ridge": Ridge(alpha=15),
            "rbf": KernelRidge(alpha=0.6, kernel="rbf", gamma=0.015),
            "extra": ExtraTreesRegressor(
                n_estimators=96, min_samples_leaf=4, n_jobs=1, random_state=62
            ),
            "forest": RandomForestRegressor(
                n_estimators=96,
                min_samples_leaf=4,
                max_features=0.8,
                n_jobs=1,
                random_state=62,
            ),
            "hist": HistGradientBoostingRegressor(
                max_iter=100, max_leaf_nodes=15, min_samples_leaf=12, random_state=62
            ),
        }
        for key, estimator in estimators.items():
            estimator.fit(x, target, sample_weight=w)
            out[f"empirical/{key}/{mode}"] = np.clip(
                offset + estimator.predict(q), 0, 100
            )
        for k in (8, 24, 64):
            estimator = KNeighborsRegressor(
                n_neighbors=min(k, len(x)), weights="distance"
            ).fit(x, target)
            out[f"empirical/knn{k}/{mode}"] = np.clip(
                offset + estimator.predict(q), 0, 100
            )
    # Reference-free and mechanistic conditioning can face a direct empirical
    # saturation curve with exactly the same transformed gas covariates.
    return out


def split_folds(frame):
    def fold(row):
        group = row.cohort + "/" + str(row.person)
        return int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 4

    return frame.apply(fold, axis=1).to_numpy()


def objective(frame, errors, domain):
    scores = {}
    for cohort in sorted(frame.cohort.unique()):
        cut = frame.cohort == cohort
        groups = frame.loc[cut, "person"].astype(str).to_numpy()
        if cohort == "Amsterdam":
            scores[cohort] = errors[cut].mean(0)
        else:
            scores[cohort] = (
                pd.DataFrame(errors[cut]).groupby(groups).mean().mean(0).to_numpy()
            )
    if domain == "conditional":
        cut = (frame.cohort == "eICU") & frame.coox_panel & frame.ref_coox_panel
        scores["eICU_optical_context"] = (
            pd.DataFrame(errors[cut])
            .groupby(frame.loc[cut, "person"].to_numpy())
            .mean()
            .mean(0)
            .to_numpy()
        )
    return scores


def score_history(history, domain):
    names, fixed = matrices(history)
    folds = split_folds(history)
    extra = {}
    for f in np.unique(folds):
        fit = folds != f
        query = ~fit
        issued = fitted(
            history.loc[fit], history.loc[query], fixed[fit], fixed[query], names
        )
        for key, val in issued.items():
            extra.setdefault(key, np.empty(len(history)))[query] = val
    methods = names + list(extra)
    bank = np.column_stack([fixed, *extra.values()])
    errors = np.abs(bank - history.so2.to_numpy()[:, None])
    scores = objective(history, errors, domain)
    mean = np.mean(list(scores.values()), axis=0)
    eligible = (
        [i for i, n in enumerate(methods) if "binding_posterior/" in n]
        if domain == "conditional"
        else [i for i, n in enumerate(methods) if "published/" in n]
    )
    winner = min(eligible, key=lambda i: (mean[i], methods[i]))
    return {
        "nominee": methods[winner],
        "historical_score": float(mean[winner]),
        "all_scores": {
            n: {k: float(s[i]) for k, s in scores.items()}
            for i, n in enumerate(methods)
        },
    }


def forecast(history, new, selection):
    names, fixed = matrices(history)
    test_names, test_fixed = matrices(new)
    if names != test_names:
        raise ValueError("Incompatible historical and new bank")
    fitted_bank = fitted(history, new, fixed, test_fixed, names)
    methods = names + list(fitted_bank)
    if selection["nominee"] not in methods:
        raise ValueError("Missing registered model")
    values = np.row_stack([test_fixed.T, *fitted_bank.values()])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite oxygen-binding estimate")
    return {"ids": new.id.to_numpy(str), "names": np.asarray(methods), "values": values}


def experiment(source, model, domain):
    history = historical_frame(
        pd.read_csv(
            model / "development/observed.csv", dtype={"person": str, "original": str}
        ),
        domain,
    )
    new = receiving_frame(source, domain)
    selection = score_history(history, domain)
    (model / "development" / (domain + "_selection.json")).write_text(
        json.dumps(selection, indent=2) + "\n"
    )
    issued = forecast(history, new, selection)
    np.savez_compressed(model / "parts" / (domain + "_classical.npz"), **issued)
    # Preserve the identical funding/input budget for public neural competitors.
    x, _ = features(history)
    q, _ = features(new)
    baseline = binding(history[GASES].to_numpy(float), "dash")
    future = binding(new[GASES].to_numpy(float), "dash")
    np.savez_compressed(
        model / "parts" / (domain + "_inputs.npz"),
        ids=issued["ids"],
        train_X=x,
        train_y=history.so2.to_numpy(float),
        test_X=q,
        train_dash=baseline,
        test_dash=future,
    )
    # Everyone retains their primary numeric submissions. These four pressure
    # representations reissue the nominated, frozen mapping as named sensitivities.
    for site, kind, temperature in [
        ("Davis", "unadjusted", None),
        ("Istanbul", "assume36", 36.0),
        ("Istanbul", "assume38", 38.0),
    ]:
        q = new[new.site == site].copy()
        for prefix in ["", "ref_"] if domain == "conditional" else [""]:
            raw = q[prefix + "po2"].to_numpy(float)
            if temperature is not None:
                coefficient = 0.013 + 0.058 / (1 + 0.243 * (raw / 100) ** 3.88)
                raw = raw * np.exp(coefficient * (37 - temperature))
            q[prefix + "po2_37"] = raw
        sub = forecast(history, q, selection)
        np.savez_compressed(model / "parts" / (domain + "_" + kind + ".npz"), **sub)
    print(
        domain,
        len(new),
        len(issued["names"]),
        selection["nominee"],
        selection["historical_score"],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("domain", choices=("conditional", "uncalibrated"))
    experiment(**vars(cli.parse_args()))
