"""Estimate reproducible protein abundance across cell-line atlases and receiving labs."""

import io
import sys
import tarfile
import warnings
import numpy as np
from scipy import linalg
from repeat_protein import (
    normalize,
    safe_mean,
    conditional_slope,
    calibrated,
    ridge,
    fill,
    historical_weight,
    combine,
)

LABS = ("CCLE", "ProCan")


def available_average(a, b, backup, wa=1.0, wb=1.0):
    mask_a = np.isfinite(a)
    mask_b = np.isfinite(b)
    mass = mask_a * wa + mask_b * wb
    return np.divide(
        fill(a) * wa + fill(b) * wb,
        mass,
        out=np.asarray(backup, dtype=float).copy(),
        where=mass > 0,
    )


def transport_delta(source_anchors, receiving_anchors, delta, old, receiving, reg):
    _, forecast = ridge(
        fill(receiving_anchors - source_anchors), delta, fill(receiving - old), reg
    )
    return forecast


def row_fit(source):
    return np.isfinite(source[:, :64]).sum(1) >= 32


def subset(table, take):
    return {
        k: (
            v[take]
            if k in {"CCLE", "ProCan", "rna", "tissue", "families", "models"}
            else v
        )
        for k, v in table.items()
    }


def build_expert(src, q, target_x):
    width = src["pilot"].size
    r = fill(normalize(src["rna"], src["rna"]))
    rq = fill(normalize(src["rna"], q["rna"]))
    g = r[:, width:]
    gq = rq[:, width:]
    # A compact RNA background retains broad differences independent of each target's transcript.
    _, _, vt = linalg.svd(r, full_matrices=False)
    pcs = r @ vt[:18].T
    pcq = rq @ vt[:18].T
    sd = np.maximum(pcs.std(0), 0.1)
    pcs /= sd
    pcq /= sd
    hist = {}
    query = {}
    for site in LABS:
        use = row_fit(src[site])
        raw = src[site][use]
        z = normalize(raw, src[site])
        zq = normalize(raw, q[site])
        aa = z[:, :width]
        yy = z[:, width:]
        aq = zq[:, :width]
        yq = zq[:, width:]
        c0 = conditional_slope(g[use], yy[use], 0.06 * sum(use))
        xs = np.c_[fill(aa), pcs]
        x0 = np.c_[fill(aq), pcq]
        xt = np.c_[fill(target_x), pcq]
        nf = xs.shape[1]
        penalty = linalg.cho_factor(xs[use].T @ xs[use] + 0.35 * sum(use) * np.eye(nf))
        slope = linalg.cho_solve(
            penalty, xs[use].T @ fill(yy[use] - c0 * g[use])
        ) / np.maximum(np.isfinite(yy[use]).mean(0), 0.3)
        bh = c0 * g + xs @ slope
        bq = c0 * gq + x0 @ slope
        bt = c0 * gq + xt @ slope
        hist[site] = dict(analog=aa, y=yy, baseline=bh, r=yy - bh)
        query[site] = dict(
            analog=aq, y=yq, baseline=bq, targetbaseline=bt, r=yq - bq, rna=c0 * gq
        )
    A, B = (hist[n] for n in LABS)
    qa, qb = (query[n] for n in LABS)
    # Estimate covariance of two *independent physical measurements* of the
    # residual. The paired counts differ across proteins because detection is incomplete.
    paired = np.isfinite(A["r"]) & np.isfinite(B["r"])
    n = paired.sum(0)
    ra = np.where(paired, A["r"], 0)
    rb = np.where(paired, B["r"], 0)
    denom = np.maximum(n, 1)
    va = (ra * ra).sum(0) / denom
    vb = (rb * rb).sum(0) / denom
    ca = (ra * rb).sum(0) / denom

    def pool(v):
        good = n >= 12
        return (n * v + 15 * np.median(v[good])) / (n + 15)

    va = np.maximum(pool(va), 0.01)
    vb = np.maximum(pool(vb), 0.01)
    cov = np.clip(pool(ca), 0.0, 0.97 * np.minimum(va, vb))
    det = va * vb - cov**2
    wa = cov * (vb - cov) / det
    wb = cov * (va - cov) / det
    a, b = qa["y"], qb["y"]
    # Where a target has never been measured in a source atlas, its model
    # supplies no background. Reweight by historical detection completeness.
    prevalence = [np.isfinite(hist[n]["y"]).sum(0) for n in LABS]
    ref = np.divide(
        qa["targetbaseline"] * prevalence[0] + qb["targetbaseline"] * prevalence[1],
        np.maximum(1, prevalence[0] + prevalence[1]),
    )
    direct = available_average(a, b, ref)
    correction = np.where(np.isfinite(b), wa, cov / va) * fill(qa["r"]) + np.where(
        np.isfinite(a), wb, cov / vb
    ) * fill(qb["r"])
    out = dict(
        rna=(qa["rna"] + qb["rna"]) / 2,
        anchor_rna=ref,
        atlas_average=direct,
        ccle_first=np.where(np.isfinite(a), a, np.where(np.isfinite(b), b, ref)),
        procan_first=np.where(np.isfinite(b), b, np.where(np.isfinite(a), a, ref)),
        half_atlas=(direct + ref) / 2,
        atlas_75=0.75 * direct + 0.25 * ref,
        shared_residual=ref + correction,
    )
    for weight in (0.12, 0.8):
        changed = []
        remaining = []
        for old, new, qold in ((A, B, qa), (B, A, qb)):
            valid = np.isfinite(old["analog"]).sum(1) >= 32
            valid &= np.isfinite(new["analog"]).sum(1) >= 32
            ydiff = new["y"] - old["y"]
            d = transport_delta(
                old["analog"][valid],
                new["analog"][valid],
                ydiff[valid],
                qold["analog"],
                target_x,
                weight,
            )
            changed.append(qold["y"] + d)
            rdiff = new["r"] - old["r"]
            dd = transport_delta(
                old["analog"][valid],
                new["analog"][valid],
                rdiff[valid],
                qold["analog"],
                target_x,
                weight,
            )
            remaining.append(np.where(np.isfinite(qold["y"]), dd, np.nan))
        out[f"linear_shift_{weight}"] = available_average(*changed, ref)
        delta = available_average(*remaining, np.zeros_like(ref))
        out[f"residual_shift_{weight}"] = ref + correction + 0.5 * delta
    return out


def development(src):
    # All receiving donors were excluded from source arrays before any operation.
    rng = np.random.default_rng(34958)
    ids = rng.permutation(len(src["families"]))
    parts = []
    labels = []
    for val in np.array_split(ids, 4):
        train = np.ones(len(ids), bool)
        train[val] = False
        source = subset(src, train)
        q = subset(src, val)
        both = row_fit(q[LABS[0]]) & row_fit(q[LABS[1]])
        q = subset(q, both)
        for target in LABS:
            n = len(q["families"])
            c = np.zeros(n, bool)
            c[: min(12, n // 2)] = True
            y = q[target][:, 64:]
            x = normalize(q[target][c, :64], q[target][:, :64], True)
            hidden = dict(q)
            hidden[target] = np.full_like(q[target], np.nan)
            bank = build_expert(source, hidden, x)
            parts.append(
                {
                    k: normalize(y[c], calibrated(v[c], y[c], v[~c]))
                    for k, v in bank.items()
                }
            )
            visible = LABS[1] if target == LABS[0] else LABS[0]
            direct_available = np.isfinite(q[visible][~c, 64:])
            labels.append(np.where(direct_available, normalize(y[c], y[~c]), np.nan))
    return {k: np.vstack([b[k] for b in parts]) for k in parts[0]}, np.vstack(labels)


def fit(src, q, dev):
    c = q["cal"]
    truth = q["calibration"]
    h = ~c
    normalized = normalize(q["x"][c], q["x"], True)
    p = build_expert(src, q, normalized)
    generic = [
        k
        for k in p
        if k not in ("shared_residual", "residual_shift_0.12", "residual_shift_0.8")
    ]
    names = list(p)
    old, y = dev
    p["generic_cv"] = combine(p, generic, historical_weight(old, y, generic))
    p["reliability_ensemble"] = combine(p, names, historical_weight(old, y, names))
    p["equal_all"] = np.mean([p[k] for k in names], axis=0)
    p["equal_direct_residual"] = (p["atlas_average"] + p["shared_residual"]) / 2
    n = {k: calibrated(v[c], truth, v[h]) for k, v in p.items()}
    sd = np.maximum(np.sqrt(safe_mean((truth - safe_mean(truth)) ** 2)), 0.1)
    # An unconstrained per-protein local regression also gets both source
    # measurements and the same calibrating target values as the nominated rule.
    design = np.stack(
        [
            p[k]
            for k in (
                "ccle_first",
                "procan_first",
                "rna",
                "anchor_rna",
                "linear_shift_0.12",
            )
        ],
        axis=-1,
    )
    for penalty in (2.0, 8.0, 24.0):
        qs = np.empty_like(n["reliability_ensemble"])
        for j in range(truth.shape[1]):
            use = np.isfinite(truth[:, j])
            x = design[c, j][use]
            if not len(x):
                qs[:, j] = 0
                continue
            xm = x.mean(0)
            ym = truth[use, j].mean()
            x = x - xm
            coef = linalg.solve(
                x.T @ x + penalty * np.eye(x.shape[1]),
                x.T @ ((truth[use, j] - ym) / sd[j]),
                assume_a="pos",
            )
            qs[:, j] = ym + (design[h, j] - xm) @ coef * sd[j]
        n[f"local_joint_{penalty}"] = qs
    n["mean"] = np.tile(safe_mean(truth), (sum(h), 1))
    return n


if __name__ == "__main__":
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as tar:
        inputs = {
            m.name.split(".")[0]: dict(np.load(io.BytesIO(tar.extractfile(m).read())))
            for m in tar
            if m.name in {p + ".npz" for p in ("source", "Shi", "NCI60", "CRC65")}
        }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        src = inputs["source"]
        dev = development(src)
        output = {}
        for panel in ("Shi", "NCI60", "CRC65"):
            pred = fit(src, inputs[panel], dev)
            output.update({panel + "__" + k: v.astype("f4") for k, v in pred.items()})
    b = io.BytesIO()
    np.savez_compressed(b, **output)
    sys.stdout.buffer.write(b.getvalue())
