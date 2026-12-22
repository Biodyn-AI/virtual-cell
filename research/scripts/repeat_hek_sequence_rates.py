"""Transfer a published sequence prediction into a measured laboratory's log decay-rate units."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def predict_rates(primary, secondary, saluki, train, query):
    """Use one measured HEK study and historical HeLa calibration. No receiving labels enter."""
    reference = primary[train]
    covariate = secondary[train]
    score = saluki[train]
    if not all(np.isfinite(a).all() for a in (reference, covariate, score, saluki[query], primary[query])):
        raise ValueError("Rate transfer requires the declared historical and sequence inputs")
    median = np.median(reference)
    corrected = covariate - np.median(covariate) + median
    direct = primary[query]
    one = LinearRegression().fit(score[:, None], reference).predict(saluki[query,None])
    isotonic = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(score, reference)
    fields = {"constant": np.full(len(query), median), "historical_HEK": direct,
              "sequence_linear": one, "sequence_isotonic": isotonic.predict(saluki[query]),
              "half_sequence": (direct+one)/2}
    # Learn a transfer from an earlier cell type to a measured HEK culture and
    # then apply the same map to the available HEK measurement in the new lab.
    x = np.column_stack([corrected,score])
    q = np.column_stack([direct,saluki[query]])
    for residual in (False, True):
        base,center = (corrected,direct) if residual else (0,0)
        models = {
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10)),
            "boost": HistGradientBoostingRegressor(loss="absolute_error", max_leaf_nodes=15,
                      min_samples_leaf=24, max_iter=100, random_state=116, early_stopping=False),
            "trees": ExtraTreesRegressor(n_estimators=80, min_samples_leaf=6, n_jobs=1, random_state=116),
        }
        for name,model in models.items():
            suffix = "residual" if residual else "direct"
            fields[name+"/"+suffix] = center+model.fit(x,reference-base).predict(q)
    return fields
