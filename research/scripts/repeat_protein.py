"""Cross-assay forecasts combining transcripts, measured anchors and complex stoichiometry."""

import argparse
import io
import sys
import warnings

import numpy as np
from scipy import linalg
from sklearn.ensemble import ExtraTreesRegressor


def safe_mean(x):
    return np.divide(np.nansum(x, axis=0), np.maximum(np.isfinite(x).sum(axis=0), 1))


def normalize(reference, query, shrink=False):
    mu = safe_mean(reference)
    sd = np.sqrt(safe_mean((reference - mu) ** 2))
    if shrink:
        n = np.isfinite(reference).sum(0)
        prior = np.median(sd[sd > 0.01]) if np.any(sd > 0.01) else 1.0
        sd = np.sqrt((n * sd**2 + 4 * prior**2) / (n + 4))
    return np.clip((query - mu) / np.maximum(sd, 0.1), -6, 6)


def fill(x):
    return np.nan_to_num(x, nan=0.0)


def calibrated(p, y, q):
    mu = safe_mean(y)
    mask = np.isfinite(y)
    center = safe_mean(np.where(mask, p, np.nan))
    x = np.where(mask, p - center, 0)
    sd = np.maximum(np.sqrt(safe_mean((y - mu) ** 2)), 0.1)
    numerator = np.sum(x * fill((y - mu) / sd), axis=0)
    denominator = np.sum(x * x, axis=0)
    pooled = np.clip(numerator.sum() / max(1e-8, denominator.sum()), 0.0, 2.0)
    beta = np.clip((numerator + 8 * pooled) / (denominator + 8), 0.0, 2.5)
    return mu + (q - center) * beta * sd


def conditional_slope(x, y, penalty):
    keep = np.isfinite(y)
    return np.sum(x * fill(y), axis=0) / (np.sum(keep * x * x, axis=0) + penalty)


def anchored_residual(a, y, q, links, shrink=0.13):
    values = np.zeros((len(q), y.shape[1]))
    for j in np.flatnonzero(links.any(0)):
        keep = np.isfinite(y[:, j])
        subset = links[:, j]
        x = a[keep][:, subset]
        gram = x.T @ x + np.eye(x.shape[1]) * max(1.0, shrink * len(x))
        values[:, j] = q[:, subset] @ linalg.solve(
            gram, x.T @ y[keep, j], assume_a="pos"
        )
    return values


def ridge(x, y, q, reg):
    gram = x.T @ x + np.eye(x.shape[1]) * reg * len(x)
    coef = linalg.solve(gram, x.T @ fill(y), assume_a="pos")
    prevalence = np.maximum(np.isfinite(y).mean(0), 0.35)
    return x @ coef / prevalence, q @ coef / prevalence


def predictors(source, query, links):
    # All receiving centering, scaling and calibration use designated references.
    q0 = query["cal"]
    a = fill(normalize(source["x"], source["x"], True))
    aq = fill(normalize(query["x"][q0], query["x"], True))
    # RNA is measured in one public release across all laboratories.
    r = fill(normalize(source["r"], source["r"]))
    rq = fill(normalize(source["r"], query["r"]))
    genes = r[:, a.shape[1] :]
    qgenes = rq[:, a.shape[1] :]
    own = r[:, : a.shape[1]]
    y = normalize(source["y"], source["y"])
    products = {}
    products["mean"] = np.zeros((len(aq), y.shape[1]))
    types = np.unique(source["t"])
    t = (source["t"][:, None] == types).astype(float)
    tq = (query["t"][:, None] == types).astype(float)
    _, products["tissue"] = ridge(t, y, tq, 0.05)
    # Within-target RNA and fixed tissue/sensor features serve different roles.
    beta = conditional_slope(genes, y, max(1.0, len(y) * 0.045))
    cis = genes * beta
    cisq = qgenes * beta
    products["cis_rna"] = cisq
    ra = conditional_slope(own, a, 0.05 * len(a))
    res_a = a - own * ra
    res_q = aq - rq[:, : a.shape[1]] * ra
    # RNA factors use historical cells only; test RNA never modifies loadings.
    _, _, vt = linalg.svd(r, full_matrices=False, lapack_driver="gesdd")
    pcs = r @ vt[:32].T
    pcq = rq @ vt[:32].T
    scale = np.maximum(pcs.std(0), 0.1)
    pcs /= scale
    pcq /= scale
    x = np.c_[a, pcs, 2 * t]
    q = np.c_[aq, pcq, 2 * tq]
    _, products["anchor_ridge"] = ridge(a, y, aq, 0.4)
    _, products["rna_factor_ridge"] = ridge(pcs, y, pcq, 0.4)
    for reg in (0.05, 0.3, 1.2):
        background, bq = ridge(x, y, q, reg)
        products[f"joint_ridge_{reg}"] = bq
        rfit, rfitq = ridge(x, y - cis, q, reg)
        products[f"cis_joint_{reg}"] = cisq + rfitq
        if reg == 0.3:
            baseline = cis + rfit
            baselineq = cisq + rfitq
    similarity = (
        q
        @ x.T
        / np.maximum(
            np.linalg.norm(q, axis=1)[:, None] * np.linalg.norm(x, axis=1)[None, :],
            1e-8,
        )
    )
    for k in (8, 24):
        ids = np.argpartition(similarity, -k, axis=1)[:, -k:]
        v = y[ids]
        products[f"neighbors_{k}"] = np.nansum(v, 1) / np.maximum(
            np.isfinite(v).sum(1), 1
        )
    kernel = np.exp(
        -np.maximum(
            0,
            (x * x).mean(1)[:, None]
            + (x * x).mean(1)[None, :]
            - 2 * x @ x.T / x.shape[1],
        )
        / 2
    )
    cross = np.exp(
        -np.maximum(
            0,
            (q * q).mean(1)[:, None]
            + (x * x).mean(1)[None, :]
            - 2 * q @ x.T / x.shape[1],
        )
        / 2
    )
    w = linalg.solve(
        kernel + 0.7 * np.eye(len(x)), fill(y - cis), assume_a="pos"
    ) / np.maximum(np.isfinite(y).mean(0), 0.35)
    products["cis_kernel"] = cisq + cross @ w
    tree = ExtraTreesRegressor(
        n_estimators=64,
        min_samples_leaf=5,
        max_features=0.65,
        random_state=856,
        n_jobs=1,
    )
    tree.fit(x, fill(y - cis))
    products["cis_trees"] = cisq + tree.predict(q) / np.maximum(
        np.isfinite(y).mean(0), 0.35
    )
    for name, pairs in (("partner", links), ("permuted", np.roll(links, 11, axis=0))):
        for shrink in (0.07, 0.4):
            correction = anchored_residual(res_a, y - baseline, res_q, pairs, shrink)
            products[f"{name}_residual_{shrink}"] = baselineq + correction
        stacked = np.c_[a, res_a]
        stackedq = np.c_[aq, res_q]
        pairs2 = np.tile(pairs, (2, 1))
        products[name + "_direct"] = cisq + anchored_residual(
            stacked, y - cis, stackedq, pairs2, 0.16
        )
        supply = anchored_residual(a, y, a, pairs, 0.12)
        supplyq = anchored_residual(a, y, aq, pairs, 0.12)
        # When transcript supply and subunit availability differ, model the limiting side.
        gate = np.minimum(cis, supply)
        gateq = np.minimum(cisq, supplyq)
        gate_mu = gate.mean(0)
        gate -= gate_mu
        gateq -= gate_mu
        gate_slope = conditional_slope(gate, y - baseline, 0.2 * len(y))
        products[name + "_limiting"] = (
            products[name + "_residual_0.07"] + gateq * gate_slope
        )
    return products


def historical_weight(candidates, y, names):
    # Separate global and gene-specific training risks. Shrink the gene-specific
    # winner to a smooth shared estimate to reduce selection noise.
    bank = np.array([candidates[k] for k in names])
    dev = np.abs(bank - y)
    risks = np.nansum(dev, 1) / np.maximum(np.isfinite(dev).sum(1), 1)
    global_risk = risks.mean(axis=1)
    global_w = np.exp(-(global_risk - global_risk.min()) / 0.025)
    global_w /= global_w.sum()
    local = np.exp(-(risks - risks.min(axis=0)) / 0.035) * global_w[:, None]
    return local / np.maximum(local.sum(0), 1e-20)


def combine(bank, names, weights):
    return np.einsum("mng,mg->ng", np.stack([bank[k] for k in names]), weights)


def train_bank(sources, query, links):
    cv = []
    ycv = []
    for site, s in enumerate(sources):
        mask = np.zeros(len(s["y"]), bool)
        mask[:12] = True
        # The site is wholly excluded from the training of this cross-site predictor.
        raw = predictors(sources[1 - site], {**s, "cal": mask}, links)
        labels = s["y"][mask]
        normalized = normalize(labels, s["y"][~mask])
        bank = {
            k: normalize(labels, calibrated(v[mask], labels, v[~mask]))
            for k, v in raw.items()
        }
        cv.append(bank)
        ycv.append(normalized)
    held = {k: np.vstack([b[k] for b in cv]) for k in cv[0]}
    yc = np.vstack(ycv)
    expert = [predictors(s, query, links) for s in sources]
    p = {k: np.mean([b[k] for b in expert], axis=0) for k in expert[0]}
    generic = [k for k in p if not k.startswith(("partner", "permuted"))]
    for prefix, title in (
        ("", "generic_ensemble"),
        ("partner", "assembly_ensemble"),
        ("permuted", "shuffled_ensemble"),
    ):
        members = generic + [k for k in cv[0] if prefix and k.startswith(prefix)]
        wg = historical_weight(held, yc, members)
        p[title] = combine(p, members, wg)
        if prefix == "partner":
            p["equal_all"] = np.mean([p[k] for k in members], axis=0)
            p["half_generic_partner"] = (
                p["generic_ensemble"] + p["partner_residual_0.07"]
            ) / 2
    return p


def fit_candidates(sources, query):
    p = train_bank(sources, query, np.array(query["links"], bool))
    mask = query["cal"].astype(bool)
    cal_y = query["y"]
    native = {k: calibrated(v[mask], cal_y, v[~mask]) for k, v in p.items()}
    sd = np.maximum(np.sqrt(safe_mean((cal_y - safe_mean(cal_y)) ** 2)), 0.1)
    standardized = normalize(cal_y, cal_y)
    xp = fill(normalize(query["x"][mask], query["x"], True))
    RNA = fill(normalize(query["r"][mask], query["r"], True))
    design = np.c_[xp, RNA / np.sqrt(RNA.shape[1] / xp.shape[1])]
    for reg in (0.3, 1.5, 5.0):
        _, val = ridge(design[mask], standardized, design[~mask], reg)
        native[f"local_ridge_{reg}"] = safe_mean(cal_y) + val * sd
    native["local_median"] = np.broadcast_to(
        np.nan_to_num(np.nanmedian(cal_y, axis=0)), (sum(~mask), len(sd))
    )
    return {k: v.astype("f4") for k, v in native.items()}


def run(stream):
    import tarfile

    with tarfile.open(fileobj=stream, mode="r|gz") as tar:
        inputs = {
            m.name.split(".")[0]: dict(np.load(io.BytesIO(tar.extractfile(m).read())))
            for m in tar
            if m.name
            in {p + ".npz" for p in ("CCLE", "ProCan", "Shi", "NCI60", "CRC65")}
        }
    sources = [inputs[n] for n in ("CCLE", "ProCan")]
    output = {}
    for n in ("Shi", "NCI60", "CRC65"):
        bank = fit_candidates(sources, inputs[n])
        output.update({n + "__" + k: v for k, v in bank.items()})
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", nargs="?", default="-")
    p.add_argument("output", nargs="?", default="-")
    a = p.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if a.input == "-":
            out = run(sys.stdin.buffer)
        else:
            with open(a.input, "rb") as f:
                out = run(f)
    if a.output == "-":
        b = io.BytesIO()
        np.savez_compressed(b, **out)
        sys.stdout.buffer.write(b.getvalue())
    else:
        np.savez_compressed(a.output, **out)
