"""Refit the frozen ridge correction after removing all measurements derived from a specified component."""

import io, sys
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def monotone_signal(curves, dose, signal):
    order = np.lexsort((dose, curves))
    sorted_curves = np.asarray(curves)[order].reshape(-1, 3)
    if not np.all(sorted_curves == sorted_curves[:, :1]) or not np.all(
        np.asarray(dose)[order].reshape(-1, 3) == [0, 1, 2]
    ):
        raise ValueError(
            "A projected control requires complete three-dose physical curves"
        )
    rows = np.asarray(signal)[order].reshape(-1, 3)
    a, b, c = rows.T
    # All four partitions of a three-concentration ordered profile are inexpensive to enumerate.
    pooled = np.broadcast_to(rows.mean(1)[:, None], rows.shape)
    m = (a + b) / 2
    k = (b + c) / 2
    plans = np.stack(
        [rows, np.column_stack([m, m, c]), np.column_stack([a, k, k]), pooled], axis=1
    )
    valid = np.all(np.diff(plans, axis=2) <= 0, axis=2)
    losses = np.square(plans - rows[:, None, :]).sum(2)
    losses[~valid] = np.inf
    best = plans[np.arange(len(rows)), losses.argmin(axis=1)]
    out = np.empty(len(signal))
    out[order] = best.ravel()
    return out


def component_inputs(x, names, curves, family, mode):
    col = names.index
    if mode == "full":
        pair = (
            ("plate_weighted_rate", "plate_weighted_median")
            if family == 83
            else ("shrunk_blend", "shrunk_blend")
        )
        return x, x[:, col(pair[0])], x[:, col(pair[1])], names
    if family == 83:
        if mode not in ("without_precision", "partial_anchor_only"):
            raise ValueError("Unexpected precision ablation")
        use = [
            i
            for i, n in enumerate(names)
            if mode == "partial_anchor_only" or not n.startswith("plate_")
        ]
        if mode == "without_precision" and len(use) != 34:
            raise ValueError("Original 34-feature schema unavailable")
        return (
            x[:, use],
            x[:, col("regularized_rate")],
            x[:, col("history_median")],
            [names[i] for i in use],
        )
    if family != 84 or mode not in ("without_peers", "without_dispersion"):
        raise ValueError("Unknown one-prior physiological component")
    base = {
        "log_molar",
        "dose_index",
        "dose_span",
        "ff",
        "days_since_previous",
        "log_vehicle",
        "log_timezero",
        "vehicle_log",
        "previous_control",
        "previous_treated_log",
        "previous_growth",
        "previous_ratio",
        "previous_plates",
        "current_plates",
        "constant_treated_fold",
        "constant_viability",
        "unshrunk_rate",
    }
    if mode == "without_peers":
        pair = ("previous_growth", "unshrunk_rate")
    else:
        pair = ("equal_peer_growth", "equal_peer_rate")
        base.update(
            {
                "peer_growth",
                "peer_ratio",
                "peer_rate",
                "peer_cell_count",
                "equal_peer_growth",
                "equal_peer_rate",
            }
        )
    use = [
        i
        for i, k in enumerate(names)
        if k in base or k.startswith(("own_previous_", "new_vehicle_"))
    ]
    blend = (x[:, col(pair[0])] + x[:, col(pair[1])]) / 2
    monotone = monotone_signal(curves, x[:, col("dose_index")], blend)
    return (
        np.column_stack([x[:, use], blend, monotone]),
        blend,
        blend,
        [names[i] for i in use] + ["ablation_blend", "ablation_monotone"],
    )


def evaluate(p, n):
    names = list(p["feature_names"])
    tr = p["context"]
    labs = p["train_sites"][tr]
    cells = p["train_cells"][tr]
    groups = np.array([a + "|" + b for a, b in zip(labs, cells)])
    _, index, nobs = np.unique(groups, return_counts=True, return_inverse=True)
    weight = 1 / nobs[index]
    for lab in np.unique(labs):
        weight[labs == lab] /= weight[labs == lab].sum()
    weight /= weight.mean()
    modes = (
        ("full", "without_precision", "partial_anchor_only")
        if n == 83
        else ("full", "without_peers", "without_dispersion")
    )
    pred = {}
    specs = {}
    for mode in modes:
        x, a, _, fields = component_inputs(
            p["train_X"], names, p["train_curves"], n, mode
        )
        q, z, m, testfields = component_inputs(
            p["query_X"], names, p["query_curves"], n, mode
        )
        if fields != testfields:
            raise ValueError("Different numerical inputs for refitting and projection")
        xx = x[tr]
        sc = StandardScaler().fit(xx)
        reg = Ridge(alpha=15.0, solver="lsqr").fit(
            sc.transform(xx), p["train_y"] - a[tr], sample_weight=weight
        )
        pred[mode] = (z + reg.predict(sc.transform(q)) + m) / 2
        specs[mode] = ",".join(fields)
        del x, q, xx, reg
    return dict(
        ids=p["query_ids"],
        train_ids=p["train_ids"][tr],
        names=np.array(modes),
        values=np.column_stack([pred[k] for k in modes]),
        column_schema=np.array([specs[k] for k in modes]),
    )


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:
        p = dict(b)
    if len(p["train_y"]) != len(p["context"]) or set(p) != set(
        (
            "train_X",
            "query_X",
            "train_y",
            "train_curves",
            "query_curves",
            "query_ids",
            "train_ids",
            "train_cells",
            "train_sites",
            "feature_names",
            "context",
        )
    ):
        raise ValueError("Native arm received extra labels")
    v = evaluate(p, int(sys.argv[1]))
    buf = io.BytesIO()
    np.savez_compressed(buf, **v)
    sys.stdout.buffer.write(buf.getvalue())
