"""Determine site-specific robustness from calibration patients before predicting two independent assays."""

import io
import sys
import tarfile
import warnings
import numpy as np
from repeat_protein import fill
from repeat_protein_fresh import (
    residual_features,
    standardized,
    group_coefficients,
    local,
    fit,
)
from repeat_protein_robust import robust_site

NOMINEE = "calibration_reliability_mixture"
LABS = ("Kalocsay", "Wang")


def calibrated_weights(losses, group, temperature):
    """Episodic validation keeps the error unit at the donor level for each group."""

    def avg(v):
        count = np.isfinite(v).sum(1)
        keep = count > 0
        if not keep.any():
            return np.nan
        return float(np.mean(np.nansum(v[keep], 1) / count[keep]))

    risk = np.asarray([avg(v) for v in losses])
    grouped = np.array(
        [
            [avg(v[:, group == g]) if np.any(group == g) else np.nan for g in range(3)]
            for v in losses
        ]
    )
    grouped = np.where(np.isfinite(grouped), grouped, risk[:, None])
    all_risk = np.column_stack([risk, grouped])
    all_risk -= all_risk.min(0)
    weights = np.exp(-all_risk / temperature)
    weights /= weights.sum(0)
    return (weights[:, :1] + weights[:, 1:]) / 2, weights[:, 0], int(np.argmin(risk))


def component_inputs(source, q):
    f, score, hist = residual_features(source, q)
    return (
        {"direct": np.concatenate([f[:, :, :1], fill(hist)], -1), "residual": f},
        np.isfinite(hist).any(-1),
        np.digitize(score, np.quantile(score, [1 / 3, 2 / 3])),
    )


def calibrated_bank(design, train, predict, raw):
    y, mu, scale = standardized(raw)
    p = {}
    for name, x in design.items():
        prior = group_coefficients(x[train], y, np.zeros(len(mu), int))
        for reg in (4, 12, 32):
            p[f"{name}_square_{reg}"] = mu + scale * local(
                y, x[train], x[predict], prior, reg
            )
            for delta in (0.25, 0.7, 1.5):
                v = robust_site(
                    x[train], y, x[predict], prior, reg, delta, np.ones_like(y)
                )
                p[f"{name}_huber_{delta}_{reg}"] = mu + scale * v
    return p


def val_losses(design, available, truth):
    # Every validation forecast has an intercept, scale and cross-gene
    # shrinkage fit entirely without the evaluated calibration family.
    n = len(truth)
    hold = []
    for row in range(n):
        train = np.arange(n) != row
        real = np.where(available[train], truth[train], np.nan)
        preds = calibrated_bank(design, train, ~train, real)
        sd = standardized(truth[train])[2]
        ok = np.isfinite(truth[train]).sum(0) >= 4
        gold = np.where(available[row] & ok, truth[row], np.nan)
        hold.append({k: abs(v[0] - gold) / sd for k, v in preds.items()})
    return {k: np.stack([b[k] for b in hold]) for k in hold[0]}


def project(inputs):
    src = inputs["source"]
    dev = [inputs[k] for k in sorted(inputs) if k.startswith("dev_")]
    hist_loss = []
    for k, q in sorted(inputs.items()):
        if not k.startswith("dev_") or len(q["y"]) < 9:
            continue
        design, available, groups = component_inputs(src, q)
        n = len(q["y"])
        c = np.arange(n) < min(12, n // 2)
        pp = calibrated_bank(design, c, ~c, np.where(available[c], q["y"][c], np.nan))
        sd = standardized(q["y"][c])[2]
        ok = np.isfinite(q["y"][c]).sum(0) >= 4
        y = np.where(available[~c] & ok, q["y"][~c], np.nan)
        hist_loss.append({k: abs(v - y) / sd for k, v in pp.items()})
    if not hist_loss:
        raise ValueError("No previous transfer study with adequate calibration")
    out = {}
    for site in LABS:
        q = inputs[site]
        c = q["cal"]
        raw = q["y"]
        design, available, groups = component_inputs(src, q)
        losses = val_losses({k: x[c] for k, x in design.items()}, available[c], raw)
        pp = calibrated_bank(design, c, ~c, np.where(available[c], raw, np.nan))
        names = sorted(pp)
        med, global_w, hard = calibrated_weights(
            [losses[k] for k in names], groups, 0.004
        )
        historical = []
        for previously in hist_loss:
            w, _, _ = calibrated_weights([previously[k] for k in names], groups, 0.004)
            historical.append(w)
        stack = np.stack([pp[k] for k in names])
        pw = np.mean(historical, axis=0)
        adaptive = {
            NOMINEE: np.einsum("mng,mg->ng", stack, med[:, groups]),
            "global_calibration_mixture": np.einsum("mng,m->ng", stack, global_w),
            "hard_calibration_choice": pp[names[hard]],
            "equal_component_mixture": stack.mean(0),
            "historical_only_mixture": np.einsum("mng,mg->ng", stack, pw[:, groups]),
        }
        base = fit(src, dev, q)
        np.testing.assert_allclose(
            base["direct_stack_pooled"], pp["direct_square_12"], rtol=3e-6, atol=2e-5
        )
        for k, v in {**base, **pp, **adaptive}.items():
            out[site + "__" + k] = v.astype("f4")
        print(site, len(names), names[hard], file=sys.stderr, flush=True)
    return out


if __name__ == "__main__":
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as archive:
        inputs = {
            m.name.split(".")[0]: dict(
                np.load(io.BytesIO(archive.extractfile(m).read()))
            )
            for m in archive
            if m.isfile() and m.name.endswith(".npz") and not m.name.startswith(".")
        }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = project(inputs)
    b = io.BytesIO()
    np.savez_compressed(b, **out)
    sys.stdout.buffer.write(b.getvalue())
