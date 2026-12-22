"""Fit equal-input point forecasts for the NCI middle-dose combination challenge."""
import argparse
import hashlib
from pathlib import Path
import numpy as np


def historical_context(record_ids, n=1536):
    keys = [hashlib.sha256(f'nci-archive-context/{k}'.encode()).digest() for k in record_ids]
    return np.argsort(keys)[:n]


def conventional(z, output, site):
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor

    names = z["features"].tolist()
    x, query, y = z["x"], z["q"], z["y"]
    train = historical_context(z["training_ids"])
    def fit(name, model, base, columns, context=slice(None)):
        path = output / f"{site}_{name}.npy"
        if path.exists():
            return
        origin = x[:, names.index(base)] if base else np.zeros(len(x))
        correction = query[:, names.index(base)] if base else np.zeros(len(query))
        model.fit(x[context][:, columns], (y-origin)[context])
        predictions = correction + model.predict(query[:, columns])
        if predictions.shape != (len(query),) or not np.isfinite(predictions).all():
            raise ValueError(f"{name} produced unsupported estimates")
        np.save(path, predictions)
        print(site, name, flush=True)

    def cat():
        return CatBoostRegressor(iterations=450, learning_rate=.08, depth=7, loss_function="MAE",
                                 verbose=False, random_seed=42, thread_count=2, allow_writing_files=False)
    def light():
        return LGBMRegressor(objective="mae", n_estimators=380, learning_rate=.067, n_jobs=2,
                             random_state=42, verbosity=-1)
    def xgb():
        return XGBRegressor(objective="reg:absoluteerror", n_estimators=320, learning_rate=.075,
                            max_depth=7, tree_method="hist", random_state=42, n_jobs=2)
    def hist():
        return HistGradientBoostingRegressor(loss="absolute_error", max_iter=230, learning_rate=.08,
                                             early_stopping=False, random_state=42)
    def ridge():
        return make_pipeline(StandardScaler(), Ridge(alpha=50))
    all_columns = np.arange(len(names))
    for base in (None, "nci", "physical", "activity_growth"):
        label = base or "direct"
        for method, estimator in (("cat",cat), ("light",light), ("ridge",ridge), ("hist",hist), ("xgb",xgb)):
            fit(f"{method}_{label}", estimator(), base, all_columns)
    for label, columns in (
        ("raw", np.arange(12)),
        ("summaries", np.arange(33)),
        ("activity_only", np.arange(52)),
        ("components_only", np.r_[0:33,52:len(names)]),
    ):
        for method, estimator in (("cat",cat), ("light",light)):
            fit(f"{method}_{label}", estimator(), "nci", columns)
    for label, base in (("direct",None), ("physical","physical")):
        fit("trees_"+label, ExtraTreesRegressor(n_estimators=100, min_samples_leaf=6,
            max_features=.6, n_jobs=2, random_state=42), base, all_columns)
        for method, estimator in (("cat",cat), ("light",light), ("ridge",ridge), ("hist",hist), ("xgb",xgb)):
            fit(f"context_{method}_{label}", estimator(), base, all_columns, train)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("site", choices=["FF", "FG"])
    args = parser.parse_args()
    output = args.directory / "classical"
    output.mkdir(exist_ok=True)
    with np.load(args.directory / f"{args.site}_inputs.npz") as packet:
        conventional(dict(packet), output, args.site)
