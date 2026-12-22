"""Transfer a normalized RNA forecast between assays with different early washout."""
import numpy as np

from repeat_rna_mature_transfer import predict_transfer

NOMINEE = "both/rank/fractional/equal_blend"


def physiological_ratio(delayed, instantaneous):
    a, b = np.asarray(delayed), np.asarray(instantaneous)
    if a.shape != b.shape or not all(np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all() for v in (a,b)):
        raise ValueError("Both kinetic forecasts must be aligned fractions")
    return np.clip(np.maximum(a,.02) / np.maximum(b,.02), .5, 2.)


def observed_fraction(normalized, ratio):
    return np.clip(normalized * ratio, 0, 1)


def predict(fit_x, query_x, y, fit_instant, query_instant, fit_fraction, query_fraction,
            fit_ratio, query_ratio, schema, kind):
    output = {}
    # Each source fit serves both the genuine correction and a matched ablation.
    for correct_train in (False,True):
        fixed = predict_transfer(fit_x, query_x, y / fit_ratio if correct_train else y,
                                 fit_instant, query_instant, fit_fraction, query_fraction,
                                 schema, kind, maximum=2.)
        for correct_query in (False,True):
            policy = {(False,False):"neither",(False,True):"query_only",
                      (True,False):"train_only",(True,True):"both"}[correct_train,correct_query]
            for name, value in fixed.items():
                output[policy+"/"+name] = observed_fraction(value, query_ratio if correct_query else 1.)
    return output
