"""Fit equal-input RNA predictors for the registered external bulk washout assays."""

import numpy as np

from repeat_rna_washout_transport import predict
from repeat_rna_zero_calibration import rank_features


def fold_inputs(train, query, fold, source, schema):
    """Keep receiving genes out of fitting and rank each study against its own early data."""
    fit = train["fold"] != fold
    if source != "pooled":
        fit &= train["site"] == source
    take = (query["fold"] == fold) & query["primary"]
    if not fit.any() or not take.any() or set(train["genes"][fit]) & set(query["genes"][take]):
        raise ValueError("Empty fold or receiving gene in supervised training")
    x, q = train["x"][fit], query["x"][take]
    if schema == "absolute":
        return fit, take, x, q
    if schema != "rank":
        raise ValueError("Unknown feature schema")
    ranked_x, ranked_q = np.empty_like(x,dtype=float), np.empty_like(q,dtype=float)
    for site in np.unique(train["site"][fit]):
        group = train["site"][fit] == site
        ranked_x[group] = rank_features(x[group],x[group])
    for site in np.unique(query["site"][take]):
        group = query["site"][take] == site
        ranked_q[group] = rank_features(query["x"][query["site"] == site],q[group])
    return fit, take, ranked_x, ranked_q


def average_donors(first, second):
    if set(first) != set(second) or any(np.shape(first[k]) != np.shape(second[k]) for k in first):
        raise ValueError("Incompatible donor predictions")
    return {k:(v+second[k])/2 for k,v in first.items()}


def issue(train, query, fold, kind):
    forecasts = {}
    source_names = sorted(set(train["site"]))
    if source_names != ["Boston","Utrecht"]:
        raise ValueError("Unexpected four-hour training sources")
    for source in [*source_names,"pooled"]:
        output = {}
        for schema in ("absolute","rank"):
            fit, take, x, q = fold_inputs(train,query,fold,source,schema)
            # Features have already been ranked separately in each physical assay.
            models = predict(x,q,train["y"][fit],train["anchor"][fit],query["anchor"][take],
                             train["fraction"][fit],query["fraction"][take],
                             train["ratio"][fit],query["ratio"][take],"absolute",kind)
            for name, value in models.items():
                policy, _, mode, method = name.split("/")
                output[f"{policy}/{schema}/{mode}/{method}"] = value
        output["constant_donor_median"] = np.full(take.sum(),np.median(train["y"][fit]))
        forecasts[source] = output
    forecasts["donor_average"] = average_donors(forecasts["Boston"],forecasts["Utrecht"])
    return {f"{source}/{name}":value for source,bank in forecasts.items()
            for name,value in bank.items()}, take
