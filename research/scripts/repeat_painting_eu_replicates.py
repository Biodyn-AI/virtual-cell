"""Predict per-well cell-body morphology before aggregating four technical replicates."""

import argparse
import hashlib
from pathlib import Path
import numpy as np
from scipy import linalg, sparse
from scipy.optimize import linprog
from sklearn.ensemble import ExtraTreesRegressor


def finite_mean(x):
    count = np.isfinite(x).sum(0)
    return np.divide(
        np.where(np.isfinite(x), x, 0).sum(0),
        count,
        out=np.full(count.shape, np.nan),
        where=count > 0,
    )


def collapse(values, which, size):
    """Chemical means preserve each feature's available wells, independent of row order."""
    totals = np.zeros((size, values.shape[1]))
    counts = np.zeros_like(totals)
    np.add.at(totals, which, np.where(np.isfinite(values), values, 0))
    np.add.at(counts, which, np.isfinite(values))
    return np.divide(
        totals, counts, out=np.full(totals.shape, np.nan), where=counts > 0
    )


def layout_panel(z, site):
    body = z["profile" + site]
    role = z["anchor"]
    if np.isfinite(body[:, ~role]).any():
        raise ValueError("Held cell-body values in the fitting archive")
    nuclei = z["nuclei" + site]
    xy = z["coords" + site]
    donor = finite_mean(z["profile21"])
    average_nuc = finite_mean(nuclei)
    average_xy = finite_mean(xy)
    average_body = finite_mean(body)[:, :8]
    known = np.isfinite(np.c_[donor, average_nuc, average_xy]).all(1)
    cal = role & known & np.isfinite(average_body).all(1)
    held = ~role & known
    assigned = np.isfinite(xy).all(2)
    plate, chemical = np.nonzero(assigned & (cal | held)[None])
    labels = z["plates" + site]
    rep = z["batches" + site]
    # The physical labels in the acquisition manifest use SITE_LIBRARY_REPLICATE.
    library = np.array([p.rsplit("_", 2)[-2] for p in labels])
    observed = nuclei[plate, chemical]
    well = np.where(np.isfinite(observed), observed, average_nuc[chemical])
    rows = dict(
        chemical=chemical,
        body=body[plate, chemical, :8],
        donor=donor[chemical],
        nuclear=well,
        mean_nuclear=average_nuc[chemical],
        xy=xy[plate, chemical],
        plate=plate,
        library=library[plate],
        replicate=rep[plate],
    )
    first = assigned.argmax(0)
    means = dict(
        chemical=np.arange(len(role)),
        body=average_body,
        donor=donor,
        nuclear=average_nuc,
        mean_nuclear=average_nuc,
        xy=average_xy,
        plate=first,
        library=library[first],
        replicate=rep[first],
    )
    return rows, means, cal, held


def subset(panel, mask):
    return {k: v[mask] for k, v in panel.items()}


def scaled(train, test):
    center = np.median(train, 0)
    dev = np.median(np.abs(train - center), 0) * 1.4826
    scale = np.maximum(dev, 0.1 * np.std(train, 0))
    scale = np.where(scale > 1e-8, scale, 1.0)
    return np.clip((train - center) / scale, -12, 12), np.clip(
        (test - center) / scale, -12, 12
    )


def bank(train, test, include_forest=True):
    """Common ridge, mixed models and local smooth random effects share the observed inputs."""

    def design(p):
        return np.c_[
            p["donor"],
            p["mean_nuclear"],
            p["nuclear"] - p["mean_nuclear"],
            p["xy"],
            p["xy"] ** 2,
        ]

    x, q = scaled(design(train), design(test))
    n, nt = scaled(train["nuclear"], test["nuclear"])
    y = train["body"]
    center = y.mean(0)
    response = y - center
    both = np.vstack([x, q])
    bn = np.vstack([n, nt])
    pos = np.vstack([train["xy"], test["xy"]])
    lin = both @ x.T / x.shape[1]
    nu = bn @ n.T / n.shape[1]
    E = np.r_[train["plate"], test["plate"]][:, None] == train["plate"][None]
    L = np.r_[train["library"], test["library"]][:, None] == train["library"][None]
    dist = np.linalg.norm(pos[:, None] - train["xy"][None], axis=2)
    local = np.exp(-0.5 * (dist / 0.25) ** 2)
    # A plate or library random intercept/slope is a block-diagonal kernel.
    # The local kernel uses only physical well locations and observed calibration targets.
    components = {
        "pooled_ridge": (lin, 1.0),
        "pooled_ridge_low": (lin, 0.15),
        "plate_intercept": (lin + 0.7 * E + 0.7 * L, 1.0),
        "mixed_slopes": (lin + 0.5 * L * (1 + nu) + 0.5 * E * (1 + nu), 1.0),
        "library_spatial": (lin + 0.5 * L * (1 + nu + local), 1.0),
        "plate_spatial": (lin + 0.5 * E * (1 + nu + local), 1.0),
        "both_spatial": (
            lin + 0.5 * L * (1 + nu + local) + 0.5 * E * (1 + nu + local),
            1.0,
        ),
        "both_spatial_strong": (
            lin + 0.5 * L * (1 + nu + local) + 0.5 * E * (1 + nu + local),
            4.0,
        ),
    }
    out = {}
    for name, (kernel, noise) in components.items():
        a = kernel[: len(x)].copy()
        a.flat[:: len(x) + 1] += noise
        weights = linalg.solve(a, response, assume_a="pos", check_finite=False)
        out[name] = center + kernel[len(x) :] @ weights
    if include_forest:
        model = ExtraTreesRegressor(
            n_estimators=96,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=20261206,
            n_jobs=2,
        )
        out["forest"] = model.fit(x, y).predict(q)
    return out


def evaluate_components(rows, means, train_ids, query_ids):
    count = len(train_ids)
    train = train_ids[rows["chemical"]] & np.isfinite(rows["body"]).all(1)
    use = query_ids[rows["chemical"]]
    if not np.all(np.isin(np.flatnonzero(query_ids), rows["chemical"][use])):
        raise ValueError("An issued chemical lacks a receiving well")
    val = subset(rows, use)
    trainrows = subset(rows, train)
    all_well = bank(trainrows, val)
    out = {
        "well_" + k: collapse(v, val["chemical"], count)[query_ids]
        for k, v in all_well.items()
    }
    for k, v in bank(subset(means, train_ids), subset(means, query_ids)).items():
        out["mean_" + k] = v
    # Fit independently for each technical run and average over each compound's
    # actual replicates. Every selected compound remains out of all training sets.
    separate = {
        k: np.full((use.sum(), 8), np.nan)
        for k in ("pooled_ridge", "mixed_slopes", "both_spatial")
    }
    for label in np.unique(val["replicate"]):
        take = val["replicate"] == label
        reference = trainrows["replicate"] == label
        if not reference.any():
            # An entirely uncalibrated technical run has no run-specific estimate.
            # Use its ordinary pooled counterpart, trained on the available runs.
            for k in separate:
                separate[k][take] = all_well[k][take]
            continue
        part = bank(subset(trainrows, reference), subset(val, take), False)
        for k in separate:
            separate[k][take] = part[k]
    for k, v in separate.items():
        out["separate_" + k] = collapse(v, val["chemical"], count)[query_ids]
    return out


def stack(training, query, target):
    """For each output, minimize held-chemical calibration absolute error over the simplex."""
    names = sorted(training)
    answers = []
    for j in range(target.shape[1]):
        p = np.column_stack([training[k][:, j] for k in names])
        # Normalize the target so convex optimization has comparable tolerance for all outputs.
        scale = max(np.median(np.abs(target[:, j] - np.median(target[:, j]))), 1e-8)
        m, n = p.shape
        eye = sparse.eye(m, format="csr")
        p = sparse.csr_matrix(p / scale)
        a = sparse.vstack(
            [sparse.hstack([p, -eye]), sparse.hstack([-p, -eye])], format="csr"
        )
        rhs = target[:, j] / scale
        eq = np.r_[np.ones(n), np.zeros(m)][None]
        fitted = linprog(
            np.r_[np.zeros(n), np.ones(m)],
            A_ub=a,
            b_ub=np.r_[rhs, -rhs],
            A_eq=eq,
            b_eq=[1.0],
            bounds=(0, None),
            method="highs",
        )
        if not fitted.success:
            raise ValueError(fitted.message)
        answers.append(np.column_stack([query[k][:, j] for k in names]) @ fitted.x[:n])
    return np.column_stack(answers)


def folds_for(ids):
    indices = sorted(
        range(len(ids)),
        key=lambda i: hashlib.sha256(("alignment-v1/" + str(ids[i])).encode()).digest(),
    )
    groups = np.empty(len(ids), int)
    groups[indices] = np.arange(len(ids)) % 5
    return groups


def predict(z, sites):
    output = {}
    for site in map(str, sites):
        rows, means, cal, held = layout_panel(z, site)
        y = means["body"][cal]
        folds = folds_for(z["ids"][cal])
        oof = {}
        for fold in np.unique(folds):
            train = cal.copy()
            train[cal] = folds != fold
            query = cal & ~train
            part = evaluate_components(rows, means, train, query)
            for k, v in part.items():
                oof.setdefault(k, np.empty_like(y))[folds == fold] = v
        issued = evaluate_components(rows, means, cal, held)
        answer = dict(issued)
        groups = {
            "replicate_ensemble": list(issued),
            "mean_first_ensemble": [k for k in issued if k.startswith("mean_")],
            "without_local_ensemble": [
                k
                for k in issued
                if k.endswith(("pooled_ridge", "pooled_ridge_low", "forest"))
            ],
            "well_only_ensemble": [k for k in issued if k.startswith("well_")],
        }
        for label, names in groups.items():
            answer[label] = stack(
                {k: oof[k] for k in names}, {k: issued[k] for k in names}, y
            )
        best = min(oof, key=lambda k: np.abs(oof[k] - y).mean())
        answer["calibration_winner"] = issued[best]
        names = sorted(answer)
        values = np.stack([answer[k] for k in names], axis=1)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite held forecast")
        output.update(
            {
                f"ids{site}": z["ids"][held],
                f"anchors{site}": z["ids"][cal],
                f"labels{site}": np.array(names),
                f"values{site}": values.astype("f4"),
            }
        )
        print(site, len(names), cal.sum(), held.sum(), flush=True)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--sites", type=int, nargs="+", default=[22, 23, 24])
    a = p.parse_args()
    with np.load(a.input) as z:
        bank_out = predict(z, a.sites)
    with a.output.open("xb") as f:
        np.savez_compressed(f, **bank_out)
