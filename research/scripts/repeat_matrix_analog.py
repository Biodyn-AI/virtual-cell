"""Estimate a missing dose-matrix well using similar measured historical surfaces."""

import argparse
import hashlib
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from repeat_matrix import features, geometry, transpose


def hashed(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def dev_split(pair, ids):
    held = np.array([hashed("analog-dev-pair/" + v) % 5 == 0 for v in pair])
    eligible = np.flatnonzero(held)
    order = sorted(eligible, key=lambda j: hashed("analog-dev-row/" + ids[j]))
    return np.flatnonzero(~held), np.array(order[:1536])


def canonical(x):
    # Sort axes by their observed high-dose and low-dose profiles. Full lexicographic
    # fallback keeps the assignment identical even for flat responses.
    rev = transpose(x)
    change = np.zeros(len(x), bool)
    equal = np.ones(len(x), bool)
    for j in (6, 1, 7, 3, 4, 0, 2, 5, 8, 9):
        change |= equal & (rev[:, j] < x[:, j])
        equal &= rev[:, j] == x[:, j]
    return np.where(change[:, None], rev, x)


def embedding(x):
    # Noise near the untreated plateau and steep dose transitions need different analogs.
    a = canonical(x)[:, :8]
    level = np.median(a, axis=1)
    return np.c_[np.arcsinh((level - 100) / 20), np.arcsinh((a - level[:, None]) / 15)]


def conditional_analog(x, y, query):
    model = NearestNeighbors(n_neighbors=min(96, len(x))).fit(embedding(x))
    distance, indices = model.kneighbors(embedding(query))
    w = np.exp(-2 * (distance / np.maximum(distance[:, -1:], 1e-8)) ** 2)
    center = geometry(x)["cross_mean"]
    at_query = geometry(query)["cross_mean"]
    values = {}
    for name, target, offset in (("direct", y, 0), ("residual", y - center, at_query)):
        local = target[indices]
        order = np.argsort(local, axis=1)
        sorted_values = np.take_along_axis(local, order, axis=1)
        cumulative = np.cumsum(np.take_along_axis(w, order, axis=1), axis=1)
        pos = np.argmax(cumulative >= 0.5 * cumulative[:, -1:], axis=1)
        values["analog/" + name] = sorted_values[np.arange(len(local)), pos] + offset
    return values


def conditioned(x, y, query, weights, *, regional_only=False):
    from repeat_tabicl_regression import tabicl_predict

    raw = np.random.default_rng(42).permutation(len(x))
    out = {}

    def fit(pred_name, idx, xq, orient):
        if orient == "canonical":
            train, held, target = canonical(x[idx]), canonical(xq), y[idx]
        elif orient == "both":
            train = np.vstack([x[idx], transpose(x[idx])])
            held = np.vstack([xq, transpose(xq)])
            target = np.tile(y[idx], 2)
        else:
            train, held, target = x[idx], xq, y[idx]
        guesses = tabicl_predict(
            features(train),
            target,
            features(held),
            weights,
            "cpu",
            8,
            query_batch_size=160,
        )
        return {
            pred_name + "/" + k: v.reshape(-1, len(xq)).mean(0)
            for k, v in guesses.items()
        }

    if not regional_only:
        for tag, n, orientation in [
            ("global", 1536, "canonical"),
            ("unsorted", 1536, "raw"),
            ("symmetric", 768, "both"),
            ("short", 512, "canonical"),
        ]:
            out.update(fit(tag, raw[:n], query, orientation))
    z, zt = embedding(x), embedding(query)
    partitions = KMeans(n_clusters=6, n_init=5, random_state=42).fit(z)
    codes = partitions.predict(zt)
    for code, centroid in enumerate(partitions.cluster_centers_):
        select = codes == code
        if not select.any():
            continue
        nearest = np.argsort(((z - centroid) ** 2).sum(1), kind="stable")
        # Give each region both a dense measured neighborhood and a global reference.
        local = nearest[:1152]
        context = np.r_[local, raw[~np.isin(raw, local)][:384]]
        for k, v in fit("region", context, query[select], "canonical").items():
            if k not in out:
                out[k] = np.zeros(len(query))
            out[k][select] = v
    return out


def cat_model():
    from catboost import CatBoostRegressor

    return CatBoostRegressor(
        iterations=700,
        depth=7,
        learning_rate=0.04,
        loss_function="MAE",
        thread_count=2,
        random_seed=42,
        allow_writing_files=False,
        verbose=False,
    )


def direct_cat(x, y, query):
    model = cat_model().fit(features(canonical(x)), y)
    return model.predict(features(canonical(query)))


def classical(x, y, query):
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.linear_model import HuberRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = {**geometry(query), **conditional_analog(x, y, query)}
    train, test = canonical(x), canonical(query)
    fx, ft = features(train), features(test)
    for kind in ("raw", "residual"):
        base = 0 if kind == "raw" else geometry(train)["cross_mean"]
        offset = 0 if kind == "raw" else geometry(test)["cross_mean"]
        for name, est in [
            (
                "cat",
                cat_model(),
            ),
            (
                "forest",
                ExtraTreesRegressor(
                    n_estimators=140,
                    min_samples_leaf=4,
                    max_features=0.8,
                    random_state=42,
                    n_jobs=2,
                ),
            ),
            (
                "boost",
                HistGradientBoostingRegressor(
                    loss="absolute_error",
                    max_iter=250,
                    min_samples_leaf=20,
                    l2_regularization=1,
                    random_state=42,
                ),
            ),
            ("huber", make_pipeline(StandardScaler(), HuberRegressor(max_iter=1000))),
        ]:
            out[name + "/" + kind] = est.fit(fx, y - base).predict(ft) + offset
    out["calibration_median"] = np.full(len(test), np.median(y))
    return out


def combine(bank):
    local, global_, analog, cat = (
        bank[n]
        for n in ("region/median", "global/median", "analog/residual", "cat/raw")
    )
    return {
        "blend/region_global_analog": 0.5 * local + 0.35 * global_ + 0.15 * analog,
        "blend/region_global": 0.5 * (local + global_),
        "blend/global_analog": 0.85 * global_ + 0.15 * analog,
        "blend/region_analog": 0.85 * local + 0.15 * analog,
        "blend/region_cat": 0.75 * local + 0.25 * cat,
        "blend/global_cat": 0.75 * global_ + 0.25 * cat,
    }


def released_history(root, site):
    old = np.load(root / f"{site}_inputs.npz")
    old_truth = np.load(root / f"{site}_truth.npz")
    truth = dict(zip(old_truth["ids"], old_truth["y"]))
    ids = old["ids"]
    y = old["y"].copy()
    held = ~old["anchor"]
    y[held] = [truth[k] for k in ids[held]]
    valid = np.isfinite(y) & np.isfinite(old["x"]).all(1)
    x, y, ids, pair = [a[valid] for a in (old["x"], y, ids, old["pair"])]
    return x, y, ids, pair


def arrays(root, site, stage):
    x, y, ids, pair = released_history(root, site)
    if stage == "development":
        train, query = dev_split(pair, ids)
        return (
            x[train],
            y[train],
            ids[train],
            x[query],
            ids[query],
            pair[query],
            y[query],
        )
    fresh = np.load(root / "analog" / f"{site}_inputs.npz")
    assert not np.isfinite(fresh["y"]).any() and not fresh["anchor"].any()
    assert not set(fresh["pair"]) & set(pair)
    ok = np.isfinite(fresh["x"]).all(1)
    return x, y, ids, fresh["x"][ok], fresh["ids"][ok], fresh["pair"][ok], None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["development", "confirmation"])
    p.add_argument("method", choices=["classical", "foundation"])
    p.add_argument("site", choices=["FF", "FG"])
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    x, y, anchors, xq, ids, _, _ = arrays(a.root, a.site, a.stage)
    guesses = (
        classical(x, y, xq)
        if a.method == "classical"
        else conditioned(x, y, xq, a.weights)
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
