"""Fit the frozen 45-minute activity models using a stream-only remote worker."""

import io
import sys

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def formulation(x):
    erk, companion, base_erk, base_companion, now_erk, now_companion = x.T
    return np.column_stack((erk-now_erk, companion-now_companion, now_erk-base_erk,
                            now_companion-base_companion))


def relaxation(x, y, weight, paired):
    use = [0, 1, 2, 3] if paired else [0, 2]
    prior = np.array([1., 0., 0., 0.])[use]
    columns = formulation(x)[:, use]
    target = y - x[:, 4]
    weight = weight / weight.sum()

    def objective(beta):
        return weight @ np.abs(columns @ beta-target) + 0.02 * np.sum((beta-prior)**2)

    # Powell handles the kinks of the absolute-error objective at zero residual.
    solution = minimize(objective, prior, method="Powell", options={"xtol": 1e-10, "ftol": 1e-12})
    if not solution.success or objective(solution.x) > objective(prior) + 1e-10:
        raise ValueError("Historical relaxation fit did not converge")
    beta = np.zeros(4)
    beta[use] = solution.x
    return beta


def forecast(x, y, groups, q):
    _, assignments, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    weight = 1 / sizes[assignments].astype(float)
    weight *= len(y)/weight.sum()
    current, base, field = q[:, 0], q[:, 2], q[:, 4]
    change = field-base
    bank = {
        "persistence": current, "field_median": field,
        "trend_half": current + change/2, "trend_full": current + change,
        "revert_half": (current+base)/2, "revert_full": base,
        "shrink_half": (current+field)/2,
    }
    weights = []
    for paired, name in ((True, "two_reporter_relaxation"), (False, "erk_relaxation")):
        coefficient = relaxation(x, y, weight, paired)
        bank[name] = field + formulation(q) @ coefficient
        weights.append(coefficient)
    # The generic competitors get both original levels and their derived changes.
    features = np.column_stack((x, formulation(x)))
    query = np.column_stack((q, formulation(q)))
    scale = StandardScaler().fit(features, sample_weight=weight)
    target = y-x[:, 0]
    for alpha in (0.01, 1, 10):
        model = Ridge(alpha=alpha).fit(scale.transform(features), target, sample_weight=weight)
        bank[f"ridge_{alpha}"] = current + model.predict(scale.transform(query))
    for name, model in (
        ("extra_trees", ExtraTreesRegressor(n_estimators=96, min_samples_leaf=8, random_state=630045, n_jobs=1)),
        ("random_forest", RandomForestRegressor(n_estimators=96, min_samples_leaf=8, random_state=630045, n_jobs=1)),
        ("boost", HistGradientBoostingRegressor(max_iter=64, max_depth=2, early_stopping=False, random_state=630045)),
    ):
        model.fit(features, target, sample_weight=weight)
        bank[name] = current + model.predict(query)
    bank["ensemble_median"] = np.median([bank[k] for k in ("extra_trees", "random_forest", "ridge_1")], axis=0)
    return bank, np.array(weights)


if __name__ == "__main__":
    import scipy
    import sklearn
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as payload:
        bank, weights = forecast(payload["train_x"], payload["train_y"], payload["groups"], payload["query_x"])
        names = sorted(bank)
        out = io.BytesIO()
        np.savez_compressed(out, ids=payload["ids"], names=names, values=np.column_stack([bank[n] for n in names]), weights=weights,
                            numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)
        sys.stdout.buffer.write(out.getvalue())
