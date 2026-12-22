"""Fit the registered ordinary forecasts and apply frozen public-model contexts."""
import io
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from repeat_hek_doubling import excluded_context


def train_models(x, y, query):
    models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=20)),
        "boost": HistGradientBoostingRegressor(loss="absolute_error", max_leaf_nodes=15,
                                               min_samples_leaf=24, max_iter=100,
                                               early_stopping=False, random_state=105),
        "extra_trees": ExtraTreesRegressor(n_estimators=100, min_samples_leaf=5,
                                           n_jobs=1, random_state=105),
    }
    forecasts = {name: model.fit(x, y).predict(query) for name, model in models.items()}
    forecasts["tree_mean"] = (forecasts["boost"] + forecasts["extra_trees"]) / 2
    return forecasts


def fit_field(packet, stage, native=None):
    if stage not in ("four", "eight"):
        raise ValueError("Unknown prediction clock")
    names = packet["physical_names"].tolist()
    genes, sites, folds = (packet[key] for key in ("genes", "site", "fold"))
    fit_x, fit_center, y = (packet[key] for key in ("four_x", "four_center", "four_y"))
    query_x = packet[stage+"_x"]
    query_center = packet[stage+"_center"]
    fit_scale, scale = packet["four_scale"], packet[stage+"_scale"]
    base = names.index("variance_shrinkage")
    valid = np.isfinite(y)
    if native is None:
        field = dict(zip(names, query_center.T))
    else:
        field = {}
    def assign(name, use, prediction):
        if name not in field:
            field[name] = np.full(len(genes), np.nan)
        field[name][use] = np.clip(prediction, 0, 1)

    for fold in np.unique(folds):
        for scope in (np.unique(sites).tolist() + ["pooled"] if native is None else ["pooled"]):
            use = folds == fold
            if scope != "pooled":
                use &= sites == scope
            tr = excluded_context(genes, sites, folds, valid, fold, scope)
            # Each physical calibrated prediction uses only same-site older labels
            # from other chromosomes. Preserve the uncalibrated components above.
            if native is None and scope != "pooled":
                for name in ("variance_shrinkage", "raw_exponential", "common_rate", "persistence"):
                    j = names.index(name)
                    offset = np.median((y[tr] - fit_center[tr, j]) / fit_scale[tr])
                    assign(name+"/local_offset", use, query_center[use, j] + scale[use]*offset)
            for mode in ("direct", "residual"):
                if native is not None and native[1] != mode:
                    continue
                initial = fit_center[tr, base] if mode == "residual" else 0
                anchor = query_center[use, base] if mode == "residual" else 0
                target = (y[tr] - initial) / fit_scale[tr]
                if native is None:
                    estimates = train_models(fit_x[tr], target, query_x[use])
                else:
                    from repeat_turnover_sparse_predict import public
                    engine, _, weights = native
                    estimates = public(fit_x[tr], target, query_x[use], engine, weights)
                for model, estimate in estimates.items():
                    label = (("pooled/" + engine + "/" + model) if native else
                             (("pooled" if scope == "pooled" else "local") + "/" + model))
                    assign(label+"/"+mode, use, anchor + scale[use]*estimate)
    if not all(np.isfinite(values).all() for values in field.values()):
        raise ValueError("Unfilled or nonfinite row in the forecast field")
    return dict(names=np.array(sorted(field)), values=np.column_stack([field[key] for key in sorted(field)]),
                genes=genes, site=sites, chrom=packet["chrom"], minimum=packet["minimum"])


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read())) as archive:
        packet = dict(archive)
    field = fit_field(packet, sys.argv[1], tuple(sys.argv[2:]) or None)
    stream = io.BytesIO()
    np.savez_compressed(stream, **field)
    sys.stdout.buffer.write(stream.getvalue())
