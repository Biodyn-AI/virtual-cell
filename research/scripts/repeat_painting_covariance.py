"""Nonlinear, plate-specific response calibration between donor cells and receiver nuclei."""

import argparse
import io
import json
import sys
import numpy as np
from scipy import linalg
from scipy.spatial.distance import cdist
from repeat_painting import standard, diag_fit, apply_diag, mixed, combine
from repeat_painting_alignment import fold_roles
from repeat_painting_alignment_nuclear import block_calibration
from repeat_painting_nuclear_study import finite_mean


def kernel_blocks(landmarks, train, test):
    """Use one distance scale for each measured part of the virtual cell."""
    select = [np.arange(8), np.arange(8, 16), np.arange(16, 24)]

    def kernels(a, b, widths):
        views = [
            np.exp(-cdist(a[:, j], b[:, j], "cityblock") / w)
            for j, w in zip(select, widths)
        ]
        body, donor_n, receiver_n = views
        add = (body + donor_n + 2 * receiver_n) / 4
        interaction = 0.5 * (body * receiver_n + donor_n * receiver_n)
        # Shared size and elongation produce approximately linear responses; the
        # product term additionally represents state-dependent changes in coupling.
        line = a @ b.T / a.shape[1]
        width = sum(widths)
        flat = np.exp(-cdist(a, b, "cityblock") / width)
        return dict(
            additive=add + 0.18 * line,
            coupled=0.55 * add + 0.45 * interaction + 0.18 * line,
            ordinary=flat + 0.18 * line,
            nuclear_only=receiver_n,
            donor_only=(body + donor_n) / 2,
        )

    widths = []
    for j in select:
        ds = cdist(landmarks[:, j], landmarks[:, j], "cityblock")
        positive = ds[ds > 0]
        widths.append(max(0.1, np.median(positive) if len(positive) else 1))
    return kernels(train, landmarks, widths), kernels(test, landmarks, widths)


def project(K, V, landmarks):
    # First rows of K are the selected inducing compounds. Use the same basis
    # at training and inference, discarding only roundoff-level eigenmodes.
    gram = (K[:landmarks] + K[:landmarks].T) / 2
    values, vectors = linalg.eigh(gram, check_finite=False)
    include = values > max(1e-9, values.max() * 1e-9)
    whitening = vectors[:, include] / np.sqrt(values[include])
    return K @ whitening, V @ whitening


def alternatives(d, n, g, y, dt, nt, gt):
    dc, ds = standard(d)
    nc, ns = standard(n)
    xd = np.clip((d - dc) / ds, -12, 12)
    xt = np.clip((dt - dc) / ds, -12, 12)
    xn = np.clip((n - nc) / ns, -12, 12)
    xnt = np.clip((nt - nc) / ns, -12, 12)
    x = np.c_[xd[:, :16], xn, xd[:, 16:]]
    t = np.c_[xt[:, :16], xnt, xt[:, 16:]]
    rng = np.random.default_rng(17300)
    order = rng.permutation(len(x))
    m = min(512, len(x))
    K, V = kernel_blocks(x[order[:m]], x[order], t)
    nx = diag_fit(d[:, 8:16], n)
    delta = n - apply_diag(d[:, 8:16], nx)
    delta_t = nt - apply_diag(dt[:, 8:16], nx)
    # Nuclear-only variation estimates local culture and acquisition effects.
    dm, dscale = standard(delta)
    z = np.c_[xn, np.clip((delta - dm) / dscale, -12, 12)]
    zt = np.c_[xnt, np.clip((delta_t - dm) / dscale, -12, 12)]
    donor = diag_fit(d[:, :8], y)
    base = apply_diag(d[:, :8], donor)
    bt = apply_diag(dt[:, :8], donor)
    outputs = {}
    for k in K:
        a, b = project(K[k], V[k], m)
        a = a[np.argsort(order)]
        for pen in (0.18, 1.8):
            # The two targets share the expensive global–plate solve. Their
            # different priors are restored only after prediction.
            many = np.c_[y, y - base]
            for local in ("pooled", "plate"):
                if k in ("donor_only", "nuclear_only") and local == "plate":
                    continue
                if local == "pooled":
                    A = np.c_[np.ones(len(a)), a]
                    B = np.c_[np.ones(len(b)), b]
                    coeff = linalg.solve(
                        A.T @ A + np.diag(np.r_[0.001, np.full(a.shape[1], pen)]),
                        A.T @ many,
                        assume_a="pos",
                    )
                    est = B @ coeff
                else:
                    est = block_calibration(a, z, g, many, b, zt, gt, pen, 24.0, False)
                initial = f"{k}_{local}_{pen}"
                outputs[initial + "_direct"] = est[:, :8]
                outputs[initial + "_transfer"] = bt + est[:, 8:]
    return outputs


def evaluate(z, donor, sites):
    common = z["ids"]
    a = z["anchor"]
    d = finite_mean(z[f"profile{donor}"])
    dcoord = finite_mean(z[f"coords{donor}"])
    out = {}
    for s in sites:
        p = z[f"profile{s}"]
        if np.isfinite(p[:, ~a]).any():
            raise ValueError("Held cell-body outcomes in source")
        nr = finite_mean(z[f"nuclei{s}"])
        y = finite_mean(p)[:, :8]
        cc = z[f"coords{s}"]
        c = finite_mean(cc)
        g = z[f"plates{s}"][np.argmax(np.isfinite(cc).all(2), axis=0)]
        inp = np.c_[d, c, c**2, np.nan_to_num(dcoord)]
        ok = np.isfinite(inp).all(1) & np.isfinite(nr).all(1)
        cal = a & ok & np.isfinite(y).all(1)
        held = ~a & ok
        dc, nc, gc, yc = inp[cal], nr[cal], g[cal], y[cal]
        folds = fold_roles(common[cal])
        oof = {}
        for i in np.unique(folds):
            h = folds == i
            part = alternatives(dc[~h], nc[~h], gc[~h], yc[~h], dc[h], nc[h], gc[h])
            for k, v in part.items():
                oof.setdefault(k, np.empty_like(yc))[h] = v
        # Compare the same estimator with and without the state-dependent interaction.
        # The control ensemble can use every pooled and within-plate component that
        # lacks the interaction, with its own independently fitted mixing weights.
        normal = mixed(
            {k: v for k, v in oof.items() if not k.startswith("coupled_")}, yc
        )
        joint = mixed(oof, yc)
        bounds = alternatives(dc, nc, gc, yc, inp[held], nr[held], g[held])
        bounds["no_interaction_stack"] = combine(bounds, normal)
        bounds["covariance_model"] = combine(bounds, joint)
        keys = sorted(bounds)
        out[f"labels{s}"] = np.array(keys)
        out[f"ids{s}"] = common[held]
        out[f"anchors{s}"] = common[cal]
        out[f"values{s}"] = np.stack([bounds[k] for k in keys], axis=1).astype(
            "float32"
        )
        out[f"settings{s}"] = np.array(json.dumps(dict(generic=normal, coupled=joint)))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--donor", type=int, required=True)
    p.add_argument("--sites", nargs="+", type=int, required=True)
    a = p.parse_args()
    with np.load(io.BytesIO(sys.stdin.buffer.read())) as z:
        arrays = evaluate(z, a.donor, a.sites)
    np.savez_compressed(sys.stdout.buffer, **arrays)
