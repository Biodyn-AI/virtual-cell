"""Combine independent early-phase estimates with kinetic residuals from co-complex proteins."""

import argparse
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from repeat_turnover_complex import role


def corrections(frame):
    x, y, anchor, groups, local = (
        frame[k] for k in ("X", "y", "anchor", "group", "local")
    )
    fit = anchor & np.isfinite(y)
    q = np.clip(x[:, 0], 0.001, 0.999)
    folds = np.array([role(s) for s in groups])
    oof = np.zeros(len(y))
    for k in np.unique(folds[fit]):
        val = fit & (folds == k)
        tr = fit & (folds != k)
        m = make_pipeline(StandardScaler(), Ridge(alpha=15.0))
        oof[val] = m.fit(x[tr], y[tr]).predict(x[val])
    # Infer a common site-level early/late curve exclusively from permitted local anchors.
    e = np.clip(
        np.median(np.log(np.clip(y[fit], 0.001, 0.999)) / np.log(q[fit])), 0.5, 10
    )
    r = np.nan_to_num(local[:, 1])
    weight = local[:, 4] / (3 + local[:, 4])
    z = weight * r
    target = y[fit] - oof[fit]
    # Fit the strength of the complex correction with weak regularization on the anchor scale.
    slope = np.clip(
        (z[fit] @ target)
        / (z[fit] @ z[fit] + 0.05 * np.var(target) * fit.sum() + 1e-12),
        0,
        1.5,
    )
    physical = np.clip(local[:, 0] + q**e - np.clip(local[:, 2], 0, 1) ** e, 0, 1)
    return dict(
        raw=r[~anchor],
        weight=weight[~anchor],
        learned=(slope * z)[~anchor],
        physical=np.nan_to_num(physical[~anchor]),
    )


def predict(adjust, bank):
    raw, rich, legacy = (
        bank[k]
        for k in ("X/foundation_medians", "rich/foundation_medians", "legacy/three_way")
    )
    reference = bank["X/direct/tabicl_median"]
    base_models = {
        "direct": reference,
        "foundation": raw,
        "rich_and_plain": (raw + rich) / 2,
        "legacy_and_plain": (legacy + raw) / 2,
    }
    w = adjust["weight"]
    out = {}
    for name, b in base_models.items():
        out[name + "/without_graph_correction"] = b
        out[name + "/fitted_correction"] = np.clip(b + adjust["learned"], 0, 1)
        out[name + "/half_correction"] = np.clip(b + 0.5 * w * adjust["raw"], 0, 1)
        out[name + "/kinetic_neighbors"] = np.clip(
            (1 - 0.5 * w) * b + 0.5 * w * adjust["physical"], 0, 1
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("site", choices=("swiss", "dundee", "dalian", "munich"))
    a = p.parse_args()
    with (
        np.load(a.root / "features" / f"{a.site}.npz") as f,
        np.load(a.root / "controls" / f"{a.site}.npz") as b,
    ):
        ids = f["ids"][~f["anchor"]]
        assert np.array_equal(ids, b["ids"])
        bank = dict(zip(b["names"], b["values"].T))
        out = predict(corrections(f), bank)
        dest = a.root / "project"
        dest.mkdir(exist_ok=True)
        np.savez_compressed(
            dest / f"{a.site}.npz",
            ids=ids,
            anchors=b["anchors"],
            names=np.array(list(out)),
            values=np.column_stack(list(out.values())),
        )
