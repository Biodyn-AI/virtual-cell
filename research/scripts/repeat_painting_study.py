"""Seal and score 16-dimensional cell-shape predictions at independent JUMP sources."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from repeat_painting import estimate

DONOR = (2, 3, 9, 10)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, v):
    p.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")


def estimate_tables(z, sites, donors=DONOR):
    x = np.stack([np.nanmean(z[f"profile{s}"], axis=0) for s in donors], axis=1)
    ids = z["ids"]
    anchors = z["anchor"]
    out = {}
    settings = {}
    for s in sites:
        p = z[f"profile{s}"]
        coords = np.nanmean(z[f"coords{s}"], axis=0)
        if np.isfinite(p[:, ~anchors]).any():
            raise ValueError("Held treated measurements present")
        y = np.full(p.shape[1:], np.nan)
        y[anchors] = np.nanmean(p[:, anchors], axis=0)
        ok = np.isfinite(x).all((1, 2)) & np.isfinite(coords).all(1)
        a = anchors & ok & np.isfinite(y).all(1)
        h = ~anchors & ok
        # Shuffle source identity only among compounds in nearby locations; retain target layout.
        indices = np.arange(h.sum())
        rng = np.random.default_rng(8149)
        bins = np.floor((coords[h] + 1) * np.array([2, 3])).clip(0, [3, 5]).astype(int)
        for group in np.unique(bins, axis=0):
            ix = np.flatnonzero(np.all(bins == group, axis=1))
            if len(ix) > 1:
                indices[ix] = np.roll(ix, rng.integers(1, len(ix)))
        xt = np.concatenate([x[h], x[h][indices]])
        pred, pars = estimate(x[a], y[a], coords[a], xt, np.tile(coords[h], (2, 1)))
        keys = sorted(pred)
        n = h.sum()
        out[f"labels{s}"] = np.array(keys)
        out[f"ids{s}"] = ids[h]
        out[f"anchors{s}"] = ids[a]
        out[f"values{s}"] = np.stack([pred[k][:n] for k in keys], axis=1)
        out[f"shuffle{s}"] = pred["coupled_shape"][n:]
        out[f"permutation{s}"] = indices
        settings[str(s)] = pars
    return out, settings


def forecast(folder, sites=(5, 6)):
    with np.load(folder / "inputs.npz") as z:
        out, settings = estimate_tables(z, sites)
    np.savez_compressed(folder / "forecasts.npz", **out)
    write(folder / "fit.json", settings)
    write(
        folder / "seal.json",
        {
            n: digest(folder / n)
            for n in ["inputs.npz", "forecasts.npz", "frozen_plan.md", "fit.json"]
        },
    )


def score(folder, sites=(5, 6)):
    for n, h in json.loads((folder / "seal.json").read_text()).items():
        if digest(folder / n) != h:
            raise ValueError(n)
    f = np.load(folder / "forecasts.npz")
    t = np.load(folder / "truth.npz")
    report = {}
    for s in sites:
        ids = f[f"ids{s}"]
        indices = {n: i for i, n in enumerate(t["ids"])}
        raw = t[f"profile{s}"][:, [indices[n] for n in ids]]
        inputs = np.load(folder / "inputs.npz")
        # A nonfinite vehicle-derived scale can invalidate a physical plate for every
        # chemical. Detect it solely from already-released calibration wells.
        calibration = inputs[f"profile{s}"][:, inputs["anchor"]]
        valid = np.isfinite(calibration).any(axis=1).all(axis=1)
        if valid.sum() < 2:
            raise ValueError(f"Too few evaluable receiving batches for site {s}")
        raw = raw[valid]
        held_plates = t[f"plates{s}"][valid]
        ok = np.isfinite(raw).all((0, 2))
        absent = ids[~ok].tolist()
        raw = raw[:, ok]
        ids = ids[ok]
        actual = raw.mean(0)
        pred = f[f"values{s}"][ok]
        labels = list(f[f"labels{s}"])
        i = labels.index("coupled_shape")
        alt = np.arange(len(labels)) != i
        alternative = np.array(
            [j for j, k in enumerate(labels) if not k.startswith("coupled_")]
        )
        loss = abs(pred - actual[:, None, :]).mean(-1)
        mean = loss.mean(0)
        best = alternative[mean[alternative].argmin()]
        rng = np.random.default_rng(202612)
        draws = rng.integers(len(ids), size=(4000, len(ids)))
        means = loss[draws].mean(1)
        # Reconstruct the physical batch mean before scoring. Repeated and omitted batches
        # change the assay reference, rather than turning replicate wells into independent chemicals.
        batch_draw = rng.integers(len(raw), size=(4000, len(raw)))
        joint = []
        for start in range(0, len(draws), 16):
            indices = draws[start : start + 16]
            responses = raw[batch_draw[start : start + 16]].mean(1)
            lo = abs(pred[None] - responses[:, :, None, :]).mean(-1)
            sampled = lo[np.arange(len(indices))[:, None], indices].mean(1)
            joint.extend(sampled[:, alternative].min(1) - sampled[:, i])
        leave = {}
        for b, n in enumerate(held_plates):
            observed = np.delete(raw, b, axis=0).mean(0)
            m = abs(pred - observed[:, None, :]).mean((0, 2))
            leave[str(n)] = float(m[alternative].min() - m[i])
        order = np.argsort(
            np.linalg.norm(pred[:, i, None] - actual[None, :], axis=-1), axis=1
        )
        rank = np.argmax(order == np.arange(len(ids))[:, None], axis=1) + 1
        report[str(s)] = dict(
            held_compounds=len(ids),
            excluded_degenerate_plates=t[f"plates{s}"][~valid].tolist(),
            calibration=len(f[f"anchors{s}"]),
            omitted=absent,
            ids=ids.tolist(),
            best=labels[best],
            mae=dict(zip(labels, mean.tolist())),
            gain=float(mean[best] - mean[i]),
            reselected_ci=np.quantile(
                means[:, alternative].min(1) - means[:, i], [0.025, 0.975]
            ).tolist(),
            joint_compound_batch_ci=np.quantile(joint, [0.025, 0.975]).tolist(),
            batch_leaveout=leave,
            including_internal_gain=float(mean[alt].min() - mean[i]),
            including_internal_ci=np.quantile(
                means[:, alt].min(1) - means[:, i], [0.025, 0.975]
            ).tolist(),
            per_feature_mae=dict(
                zip(t["features"].tolist(), abs(pred[:, i] - actual).mean(0).tolist())
            ),
            identity_shuffle_mae=float(abs(f[f"shuffle{s}"][ok] - actual).mean()),
            top1=float(np.mean(rank == 1)),
            median_rank=float(np.median(rank)),
            repeat_half_mae=float(abs(raw[::2].mean(0) - raw[1::2].mean(0)).mean()),
            paired_gain_by_compound=dict(
                zip(ids.tolist(), (loss[:, best] - loss[:, i]).tolist())
            ),
        )
        print(
            s,
            len(ids),
            mean[i],
            labels[best],
            mean[best],
            report[str(s)]["reselected_ci"],
            report[str(s)]["joint_compound_batch_ci"],
        )
    write(folder / "scores.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "score"])
    p.add_argument("folder", type=Path)
    p.add_argument("--sites", nargs="+", type=int, default=[5, 6])
    a = p.parse_args()
    (forecast if a.stage == "freeze" else score)(a.folder, a.sites)
