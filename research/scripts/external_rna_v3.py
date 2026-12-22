"""Calibrate RNA perturbation forecasts with a small disjoint receiving pilot."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from external_rna_v2 import identity_statistics, normalized, paired_interval, row_error, sha

PRIMARY = "calibrated_transfer"
INPUTS = ("raw", "day6", "v2", "ridge")


def robust_amplitudes(x, y):
    """Pooled nonnegative Huber slopes, with a small ridge stabilizer for collinear donors."""
    flat = np.ascontiguousarray(x.reshape(-1, x.shape[-1]))
    response = y.ravel()
    weights = np.ones(len(response))
    eps = max(0.005, 0.25 * np.median(abs(response)))
    for _ in range(5):
        weighted = flat * weights[:, None]
        gram = weighted.T @ flat
        stabilizer = np.maximum(np.diag(gram) * 0.002, 1e-9)
        chol = np.linalg.cholesky(gram + np.diag(stabilizer))
        beta, _ = nnls(chol.T, np.linalg.solve(chol, weighted.T @ response))
        weights = 1 / np.maximum(eps, abs(response - flat @ beta))
    return beta


def options(train, y, query):
    """Enumerate the same modeling choices for inner validation and frozen forecasts."""
    median = np.median(y, axis=0)
    yield "unchanged", {}, np.zeros_like(query["raw"])
    yield "pilot_median", {}, np.broadcast_to(median, query["raw"].shape)
    yield "pilot_mean", {}, np.broadcast_to(y.mean(0), query["raw"].shape)
    for key, method in zip(INPUTS, ("raw_liu", "raw_day6", "v2", "historical_ridge")):
        yield method, {}, query[key]
    if "liu_bilinear" in query:
        yield "liu_bilinear", {}, query["liu_bilinear"]

    # Cosine similarity in the raw historical screen is available for every query.
    centered = np.mean(train["raw"], axis=0)
    source = normalized(train["raw"] - centered)
    cross = normalized(query["raw"] - centered) @ source.T
    gram = source @ source.T
    for penalty in (0.3, 1., 4.):
        local = cross @ np.linalg.solve(gram + penalty * np.eye(len(y)), y - median)
        for offset in (0., 0.5, 1.):
            yield "pilot_kernel_ridge", dict(penalty=penalty, offset=offset), offset * median + local

    # Distinct baselines allow the cheaper donor rules the same calibration targets.
    for offset in (0., 0.5, 1.):
        for key in train:
            center = offset * np.median(train[key], axis=0)
            xt, xq = train[key] - center, query[key] - center
            beta = robust_amplitudes(xt[:, :, None], y - offset * median)
            yield "calibrated_" + key, dict(offset=offset), offset * median + beta[0] * xq

        channels = ("raw", "day6", "v2")
        train_bank = np.stack([train[k] for k in channels], axis=-1)
        query_bank = np.stack([query[k] for k in channels], axis=-1)
        centers = offset * np.median(train_bank, axis=0)
        xt, xq = train_bank - centers, query_bank - centers
        yc = y - offset * median
        beta = robust_amplitudes(xt, yc)
        mapped = xt @ beta
        prediction = xq @ beta
        yield "pooled_calibration", dict(offset=offset), offset * median + prediction

        # Shrink RNA-specific reliability toward a common slope. Only pilot rows
        # enter these sums. Penalize unreliable extremes from weak donor effects.
        ss = (mapped ** 2).sum(0)
        prior = 2 * (np.median(ss) + ss / len(y)) + 1e-7
        reliability = np.clip(((mapped * yc).sum(0) + prior) / (ss + prior), 0, 2)
        for gene_gain in (0., 0.5, 1.):
            gene = (1 - gene_gain) + gene_gain * reliability
            residual = yc - mapped * gene
            local = cross @ np.linalg.solve(gram + np.eye(len(y)), residual)
            for local_gain in (0., 0.5, 1.):
                cfg = dict(offset=offset, gene_gain=gene_gain, local_gain=local_gain)
                yield PRIMARY, cfg, offset * median + prediction * gene + local_gain * local


def fit_forecasts(train, y, query):
    if len(y) < 3 or not np.isfinite(y).all():
        raise ValueError("Require three finite pilot rows")
    for key in INPUTS:
        if train[key].shape != y.shape or query[key].shape[1] != y.shape[1]:
            raise ValueError("Model-input axes differ")
        if not np.isfinite(train[key]).all() or not np.isfinite(query[key]).all():
            raise ValueError("Nonfinite modeling input")
    losses = {}
    for i in range(len(y)):
        fit = np.arange(len(y)) != i
        for name, cfg, p in options({k:v[fit] for k,v in train.items()}, y[fit],
                                    {k:v[i:i+1] for k,v in train.items()}):
            key = name, json.dumps(cfg, sort_keys=True)
            losses[key] = losses.get(key, 0.) + np.mean(abs(p[0] - y[i])) / len(y)
    selected = {}
    for (name, cfg), loss in losses.items():
        if name not in selected or loss < selected[name]["pilot_mae"]:
            selected[name] = dict(settings=json.loads(cfg), pilot_mae=float(loss))
    predictions = {name:pred for name,cfg,pred in options(train,y,query)
                   if cfg == selected[name]["settings"]}
    return selected, predictions


def freeze(folder):
    reg = json.loads((folder / "registration.json").read_text())
    if sha(folder / "historical.npz") != reg["input_sha256"]:
        raise ValueError("Historical bank changed after registration")
    with np.load(folder/"historical.npz") as bank, np.load(folder/"pilot.npz") as obs:
        if list(obs["targets"]) != reg["pilot"] or not np.array_equal(bank["genes"], obs["genes"]):
            raise ValueError("Unexpected pilot axes")
        targets = bank["targets"].tolist()
        train = [targets.index(t) for t in reg["pilot"]]
        query = [targets.index(t) for t in reg["held"]]
        genes = np.isfinite(obs["observed"]).all(0)
        features = [*INPUTS] + (["liu_bilinear"] if "liu_bilinear" in bank else [])
        x = {k:bank[k][train][:,genes] for k in features}
        q = {k:bank[k][query][:,genes] for k in features}
        y = obs["observed"][:,genes]
        config, predictions = fit_forecasts(x, y, q)
        np.savez_compressed(folder/"forecasts.npz", targets=reg["held"], genes=bank["genes"][genes], **predictions)
        np.savez_compressed(folder/"fit.npz", targets=reg["pilot"], genes=bank["genes"][genes],
                            y=y, settings=json.dumps(config[PRIMARY]["settings"]), **x)
    receipt = dict(forecast_sha256=sha(folder/"forecasts.npz"), fit_sha256=sha(folder/"fit.npz"),
                   pilot_sha256=sha(folder/"pilot.npz"), historical_sha256=reg["input_sha256"],
                   plan_sha256=reg["plan_sha256"], model_script_sha256=sha(Path(__file__)), choices=config)
    (folder/"seal.json").write_text(json.dumps(receipt,indent=2))


def score(folder):
    receipt = json.loads((folder/"seal.json").read_text())
    if receipt["forecast_sha256"] != sha(folder/"forecasts.npz") or receipt["model_script_sha256"] != sha(Path(__file__)):
        raise ValueError("Frozen forecasts or model changed")
    with np.load(folder/"forecasts.npz") as f, np.load(folder/"held.npz") as obs:
        if not np.array_equal(f["targets"], obs["targets"]):
            raise ValueError("Unexpected held roster")
        positions = {g:i for i,g in enumerate(obs["genes"])}
        axis = [positions[g] for g in f["genes"]]
        y = obs["observed"][:,axis]
        if np.min(np.isfinite(y).sum(1)) < 100:
            raise ValueError("Insufficient RNA measurements")
        rows = {k:(row_error(y,f[k]), *identity_statistics(y,f[k]))
                for k in f.files if k not in ("targets","genes")}
        scores = {}
        for name,(mae,marg,leave) in rows.items():
            d = rows[PRIMARY][2] - leave
            se = np.sqrt((len(d)-1)/len(d) * ((d-d.mean())**2).sum())
            dm = float((rows[PRIMARY][1]-marg).mean())
            scores[name] = dict(mae=float(mae.mean()),identity=float(marg.mean()),
                                error_gain_primary_95=paired_interval(mae-rows[PRIMARY][0]),
                                identity_gain_primary_95=[dm-1.96*se,dm+1.96*se],
                                target_mae=mae.tolist(),target_identity=marg.tolist())
        summary = dict(targets=f["targets"].tolist(), genes=len(axis),
                       minimum_measured_genes=int(np.isfinite(y).sum(1).min()),
                       seal_sha256=sha(folder/"seal.json"), held_sha256=sha(folder/"held.npz"),
                       units="full-library fractions in within-capture control standard deviations",
                       metrics=scores)
    (folder/"scores.json").write_text(json.dumps(summary,indent=2))


def predict(fit, source, output):
    with np.load(fit) as saved, np.load(source) as bank:
        if not np.array_equal(saved["genes"], bank["genes"]):
            raise ValueError("Supply donor features on the fitted gene axis")
        cfg = json.loads(str(saved["settings"]))
        for name, settings, pred in options({k:saved[k] for k in INPUTS},saved["y"],{k:bank[k] for k in INPUTS}):
            if name == PRIMARY and settings == cfg:
                np.savez_compressed(output,targets=bank["targets"],genes=bank["genes"],effect=pred)
                return
        raise ValueError("Unsupported fitted configuration")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="mode", required=True)
    for mode in ("freeze","score"):
        actions.add_parser(mode).add_argument("folder",type=Path)
    inference = actions.add_parser("predict")
    for arg in ("fit","source","output"):
        inference.add_argument(arg,type=Path)
    args = parser.parse_args()
    if args.mode == "predict":
        predict(args.fit,args.source,args.output)
    elif args.mode == "freeze":
        freeze(args.folder)
    else:
        score(args.folder)
