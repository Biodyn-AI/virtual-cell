"""Cross-assay prediction of donor protein abundance from its RNA and measured historical residuals."""

import io
import sys
import tarfile
import warnings
import numpy as np
from scipy import linalg
from repeat_protein import fill, normalize, safe_mean

LABS = ("CCLE", "ProCan")
NOMINEE = "reliability_strata_12"


def residual_features(source, query):
    """Residualize within each originating assay and source donor population."""
    r = fill(normalize(source["rna"], source["rna"]))
    rq = fill(normalize(source["rna"], query["rna"]))
    features = [rq]
    history = []
    observed = []
    for site in LABS:
        h = normalize(source[site], source[site])
        q = normalize(source[site], query[site])
        valid = np.isfinite(h)
        center = safe_mean(np.where(valid, r, np.nan))
        g = r - center
        slopes = (g * fill(h)).sum(0) / np.maximum((g * g * valid).sum(0), 0.001)
        history.append(h - g * slopes)
        features.append(fill(q - (rq - center) * slopes))
        observed.append(q)
    ok = np.isfinite(history[0]) & np.isfinite(history[1])
    rn = [np.where(ok, h, np.nan) for h in history]
    centered = [fill(h - safe_mean(h)) for h in rn]
    a, b = centered
    corr = (a * b).sum(0) / np.maximum(np.sqrt((a * a).sum(0) * (b * b).sum(0)), 1e-8)
    return np.stack(features, -1), corr, np.stack(observed, -1)


def fit_coefficients(x, y, prior, penalty):
    valid = np.isfinite(y)
    n = np.maximum(valid.sum(0), 1)
    xm = (x * valid[..., None]).sum(0) / n[:, None]
    ym = safe_mean(y)
    design = (x - xm) * valid[..., None]
    gram = np.einsum("ngk,ngl->gkl", design, design)
    k = x.shape[-1]
    strength = np.broadcast_to(penalty, (y.shape[1],))
    gram += (strength + 1e-8)[:, None, None] * np.eye(k)
    rhs = np.einsum("ngk,ng->gk", design, fill(y - ym)) + strength[:, None] * prior
    w = np.linalg.solve(gram, rhs[..., None])[..., 0]
    return w, ym - (xm * w).sum(-1)


def standardized(y):
    mu = safe_mean(y)
    sd = np.maximum(np.sqrt(safe_mean((y - mu) ** 2)), 0.20)
    return (y - mu) / sd, mu, sd


def group_coefficients(x, y, groups, prior=None, penalty=0.0):
    # Center within each protein; give each protein one vote and shrink an
    # entire study according to its independent donor count, not the gene count.
    ng = y.shape[1]
    answer = np.zeros((ng, x.shape[-1]))
    for g in np.unique(groups):
        axis = groups == g
        yy = y[:, axis]
        xx = x[:, axis]
        valid = np.isfinite(yy)
        n = valid.sum(0)
        w = np.divide(1.0, np.maximum(n, 1))
        mu = safe_mean(yy)
        xm = (xx * valid[..., None]).sum(0) * w[:, None]
        z = valid[..., None] * (xx - xm)
        good = n >= 3
        z = z[:, good]
        rr = fill(yy[:, good] - mu[good])
        w = w[good]
        gram = np.einsum("ngk,ngl,g->kl", z, z, w) / max(sum(good), 1)
        rhs = np.einsum("ngk,ng,g->k", z, rr, w) / max(sum(good), 1)
        coeff = (
            np.mean(prior[axis], axis=0) if prior is not None else np.zeros(x.shape[-1])
        )
        strength = penalty / max(np.mean(n[good]) if good.any() else 1, 1)
        answer[axis] = linalg.solve(
            gram + np.eye(x.shape[-1]) * (strength + 0.0001),
            rhs + strength * coeff,
            assume_a="pos",
        )
    return answer


def local(y, cal, held, prior, penalty):
    w, intercept = fit_coefficients(cal, y, prior, penalty)
    return intercept + np.einsum("ngk,gk->ng", held, w)


def fit(source, dev, query):
    f, score, historical = residual_features(source, query)
    groups = np.digitize(score, np.quantile(score, [1 / 3, 2 / 3]))
    pooled = np.zeros_like(groups)
    prior_by = {}
    # Transfer learning uses the previous labs' outcomes in donor families that
    # have no biological overlap with these new target studies.
    for name, bins in (("conditional", groups), ("generic", pooled)):
        past = []
        for d in dev:
            x, _, obs = residual_features(source, d)
            valid = np.isfinite(obs).any(-1)
            y = standardized(np.where(valid, d["y"], np.nan))[0]
            if len(y) >= 4:
                past.append(group_coefficients(x, y, bins))
        if not past:
            raise ValueError("No previous transfer study with enough donors")
        prior_by[name] = np.mean(past, 0)
    c = query["cal"]
    h = ~c
    raw = query["y"]
    seen = np.isfinite(historical).any(-1)
    y, mu, scale = standardized(np.where(seen[c], raw, np.nan))

    def report(est):
        return mu + scale * est

    zero = np.zeros((len(groups), 3))
    out = {"mean": np.tile(mu, (sum(h), 1))}
    for name, index in (("cis", 0), ("ccle_residual", 1), ("procan_residual", 2)):
        v = f[:, :, index : index + 1]
        prior = group_coefficients(v[c], y, pooled)
        out[name] = report(local(y, v[c], v[h], prior, 8))
    # Take the available mean only where measured, retaining a missing-origin
    # indicator implicitly by zero-centering any missing historical residual.
    direct = np.nansum(historical, -1) / np.maximum(np.isfinite(historical).sum(-1), 1)
    for name, v in (
        ("direct_affine", direct),
        (
            "ccle_first",
            np.where(np.isfinite(historical[:, :, 0]), historical[:, :, 0], direct),
        ),
        (
            "procan_first",
            np.where(np.isfinite(historical[:, :, 1]), historical[:, :, 1], direct),
        ),
    ):
        xx = v[..., None]
        prior = group_coefficients(xx[c], y, pooled)
        out[name] = report(local(y, xx[c], xx[h], prior, 8))
    for mix in (0.25, 0.5, 0.75):
        out[f"blend_{mix}"] = (1 - mix) * out["cis"] + mix * out["direct_affine"]
    direct_bank = np.concatenate([f[:, :, :1], fill(historical)], -1)
    for name, xx in (("direct_stack", direct_bank), ("residual_stack", f)):
        for pen in (0.0, 4.0, 12.0, 32.0):
            out[f"{name}_{pen}"] = report(
                local(y, xx[c], xx[h], zero, pen if pen else 0.01)
            )
        global_local = group_coefficients(xx[c], y, pooled)
        out[name + "_pooled"] = report(local(y, xx[c], xx[h], global_local, 12))
    for name, bins in (("generic", pooled), ("conditional", groups)):
        past = prior_by[name]
        tuned = group_coefficients(f[c], y, bins, past, 8)
        out[name + "_prior"] = report(local(y, f[c], f[h], past, 12))
        for penalty in (4, 12, 32):
            key = (
                "reliability_strata" if name == "conditional" else "generic_empirical"
            ) + f"_{penalty}"
            out[key] = report(local(y, f[c], f[h], tuned, penalty))
    # Identical donor inputs also permit conventional across-protein nearest
    # donor and sample-space kernel ridge predictions fit at this receiving site.
    complete = np.concatenate(
        [f[:, :, 0], fill(historical[:, :, 0]), fill(historical[:, :, 1])], 1
    )
    norm = np.linalg.norm(complete, axis=1)
    sim = complete[h] @ complete[c].T / np.maximum(norm[h, None] * norm[None, c], 1e-10)
    for k in (3, 7):
        idx = np.argsort(-sim, axis=1)[:, : min(k, sum(c))]
        neighbors = y[idx]
        out[f"nearest_{k}"] = report(
            np.nansum(neighbors, 1) / np.maximum(np.isfinite(neighbors).sum(1), 1)
        )
    xc = complete[c]
    mq = xc.mean(0)
    xc = xc - mq
    xq = complete[h] - mq
    K = xc @ xc.T / xc.shape[1]
    Kq = xq @ xc.T / xc.shape[1]
    for pen in (0.15, 1.0):
        solved = linalg.solve(K + pen * np.eye(len(K)), fill(y), assume_a="pos")
        out[f"profile_ridge_{pen}"] = report(
            Kq @ solved / np.maximum(np.isfinite(y).mean(0), 0.25)
        )
    return out


if __name__ == "__main__":
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as archive:
        inputs = {
            m.name.split(".")[0]: dict(
                np.load(io.BytesIO(archive.extractfile(m).read()))
            )
            for m in archive
            if m.name
            in {
                k + ".npz"
                for k in (
                    "Guo",
                    "Lawrence",
                    "source",
                    "dev_Shi",
                    "dev_CRC65",
                    "dev_NCI60",
                )
            }
        }
    dev = [a for k, a in inputs.items() if k.startswith("dev_")]
    output = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        src = inputs["source"]
        for key in ("Lawrence", "Guo"):
            output.update(
                {
                    key + "__" + n: v.astype("f4")
                    for n, v in fit(src, dev, inputs[key]).items()
                }
            )
    b = io.BytesIO()
    np.savez_compressed(b, **output)
    sys.stdout.buffer.write(b.getvalue())
