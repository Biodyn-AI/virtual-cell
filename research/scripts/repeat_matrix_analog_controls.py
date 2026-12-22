"""Issue independent published model and conventional controls on the identical archive."""

import argparse
from pathlib import Path
import numpy as np
from repeat_matrix import features, transpose
from repeat_matrix_analog import arrays, canonical


def tabdpt(x, y, query, weights):
    import torch
    from tabdpt import TabDPTRegressor, distribution_mean, distribution_median

    torch.set_num_threads(2)
    model = TabDPTRegressor(
        model_weight_path=str(weights),
        device="cpu",
        use_flash=False,
        compile=False,
        verbose=False,
    )
    model.fit(features(canonical(x)), y)
    output = model.predict(
        features(canonical(query)),
        n_ensembles=8,
        context_size=1536,
        batch_size=384,
        seed=42,
        output_type="full",
    )
    return {
        "tabdpt/mean": distribution_mean(output),
        "tabdpt/median": distribution_median(output),
    }


def legacy(root, site, x, y, anchors, xq, weights, recorded=False):
    from repeat_tabicl_regression import tabicl_predict

    old = np.load(root / f"{site}_inputs.npz")
    original = set(old["ids"][old["anchor"]])
    selected = np.flatnonzero([i in original for i in anchors])
    # In development some original calibration pairs belong to the validation split.
    # Fill the context with previously released training pairs only.
    if len(selected) < 512:
        others = np.flatnonzero([i not in original for i in anchors])
        selected = np.r_[selected, others[: 512 - len(selected)]]
    xfit = x[selected]
    train = xfit if recorded else np.vstack([xfit, transpose(xfit)])
    test = xq if recorded else np.vstack([xq, transpose(xq)])
    estimates = tabicl_predict(
        features(train),
        y[selected] if recorded else np.tile(y[selected], 2),
        features(test),
        weights,
        "cpu",
        8,
        query_batch_size=160,
    )
    if recorded:
        return {"recorded/direct_" + k: v for k, v in estimates.items()}
    return {
        "legacy/direct_" + k: v.reshape(2, -1).mean(0) for k, v in estimates.items()
    }


def conventional(x, y, xq):
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor
    from sklearn.kernel_approximation import Nystroem
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge

    out = {}
    for name, est in [
        (
            "lightgbm",
            LGBMRegressor(
                n_estimators=550,
                num_leaves=24,
                learning_rate=0.035,
                objective="regression_l1",
                verbosity=-1,
                n_jobs=2,
                random_state=42,
            ),
        ),
        (
            "xgboost",
            XGBRegressor(
                n_estimators=500,
                max_depth=5,
                learning_rate=0.035,
                objective="reg:squarederror",
                n_jobs=2,
                random_state=42,
            ),
        ),
        (
            "kernel",
            make_pipeline(
                StandardScaler(),
                Nystroem(n_components=384, gamma=0.04, random_state=42),
                Ridge(alpha=1.5),
            ),
        ),
    ]:
        out[name + "/direct"] = est.fit(features(canonical(x)), y).predict(
            features(canonical(xq))
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["development", "confirmation"])
    p.add_argument(
        "method", choices=["legacy", "tabdpt", "boosted", "kumo", "recorded"]
    )
    p.add_argument("site", choices=["FF", "FG"])
    p.add_argument("--weights", type=Path, required=True)
    a = p.parse_args()
    x, y, anchors, xq, ids, _, _ = arrays(a.root, a.site, a.stage)
    if a.method == "tabdpt":
        guesses = tabdpt(x, y, xq, a.weights)
    elif a.method == "kumo":
        from repeat_kumo_regression import kumo_predict

        pick = np.random.default_rng(42).permutation(len(x))[:1024]
        values = kumo_predict(
            features(canonical(x[pick])),
            y[pick],
            features(canonical(xq)),
            a.weights,
            chunk=128,
        )
        guesses = {"kumo/" + k: v for k, v in values.items()}
    elif a.method == "boosted":
        guesses = conventional(x, y, xq)
    else:
        guesses = legacy(
            a.root,
            a.site,
            x,
            y,
            anchors,
            xq,
            a.weights,
            recorded=a.method == "recorded",
        )
    folder = a.root / "analog" / a.stage
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        folder / f"{a.site}_{a.method}.npz",
        ids=ids,
        anchors=anchors,
        names=np.array(list(guesses)),
        values=np.column_stack(list(guesses.values())),
    )
    print(a.site, a.method, len(x), len(xq), len(guesses), flush=True)
