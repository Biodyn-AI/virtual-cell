"""Score production chemicals with plate- and batch-clustered uncertainty."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_painting_study import digest, write


def pattern_weights(raw, groups):
    # A chemical measured on multiple plates has one unit of total weight, split
    # between those physical plates for the clustered analysis.
    present = np.isfinite(raw).all(2).astype(float)
    allocation = present / np.maximum(present.sum(0), 1)
    return np.stack([allocation[groups == g].sum(0) for g in np.unique(groups)])


def cluster_draws(loss, membership, rng, iterations=6000):
    m = len(membership)
    weights = rng.multinomial(m, np.full(m, 1 / m), size=iterations)
    sums = membership @ loss
    return weights @ sums / np.maximum(1, (weights @ membership.sum(1))[:, None])


def assessment(folder, nuclear=False):
    for n, h in json.loads((folder / "seal.json").read_text()).items():
        if digest(folder / n) != h:
            raise ValueError(n)
    f = np.load(folder / "forecasts.npz")
    t = np.load(folder / "truth.npz")
    inp = np.load(folder / "inputs.npz")
    outputs = {}
    registry = json.loads((folder / "registry.json").read_text())
    sites = registry.get("receivers", (5, 11) if nuclear else (6, 10))
    for s in sites:
        ids = f[f"ids{s}"]
        byid = {n: j for j, n in enumerate(t["ids"])}
        ix = [byid[n] for n in ids]
        raw = t[f"profile{s}"][:, ix]
        if nuclear:
            raw = raw[:, :, :8]
        # Partial plate-level spectra are excluded in their entirety.
        complete = np.isfinite(raw).all(2)
        raw = np.where(complete[:, :, None], raw, np.nan)
        ok = complete.any(0)
        missing = ids[~ok].tolist()
        ids = ids[ok]
        raw = raw[:, ok]
        value = np.nansum(raw, axis=0) / np.isfinite(raw).sum(0)
        pred = f[f"values{s}"][ok]
        methods = list(f[f"labels{s}"])
        who = methods.index("coupled_shape")
        others = np.array(
            [
                i
                for i, k in enumerate(methods)
                if not k.startswith(("coupled_", "nuclear_coupled_"))
            ]
        )
        total = np.abs(pred - value[:, None, :])
        loss = total.mean(2)
        mean = loss.mean(0)
        best = others[mean[others].argmin()]
        rng = np.random.default_rng(8143)
        bootstrap = []
        for _ in range(60):
            ids_draw = rng.integers(len(ids), size=(100, len(ids)))
            bootstrap.append(loss[ids_draw].mean(1))
        bootstrap = np.concatenate(bootstrap)

        def interval(draw):
            return np.quantile(
                draw[:, others].min(1) - draw[:, who], [0.025, 0.975]
            ).tolist()

        plate = pattern_weights(raw, t[f"plates{s}"])
        batch = pattern_weights(raw, t[f"batches{s}"])
        pdraw = cluster_draws(loss, plate, rng)
        bdraw = cluster_draws(loss, batch, rng)
        leave = {}
        for g in np.unique(t[f"batches{s}"]):
            batch_sub = raw[t[f"batches{s}"] != g]
            count = np.isfinite(batch_sub).sum(0)
            keep = (count > 0).all(1)
            if not np.any(keep):
                leave[g] = None
                continue
            y = np.nansum(batch_sub[:, keep], axis=0) / count[keep]
            err = np.abs(pred[keep] - y[:, None, :]).mean((0, 2))
            leave[g] = float(err[others].min() - err[who])
        donor_intervals = {}
        for d in registry.get("donors", (9,) if nuclear else (2, 3)):
            site_indices = {n: j for j, n in enumerate(inp["ids"])}
            arr = inp[f"profile{d}"][:, [site_indices[n] for n in ids]]
            donor_intervals[str(d)] = interval(
                cluster_draws(loss, pattern_weights(arr, inp[f"plates{d}"]), rng)
            )
        repeat = complete[:, ok].sum(0) > 1
        repeat_error = []
        for j in np.flatnonzero(repeat):
            vv = raw[np.isfinite(raw[:, j]).all(1), j]
            repeat_error.append(
                float(np.abs(vv[::2].mean(0) - vv[1::2].mean(0)).mean())
            )
        outputs[str(s)] = dict(
            scored=len(ids),
            calibrators=len(f[f"anchors{s}"]),
            omitted=missing,
            plates=len(t[f"plates{s}"]),
            batches=len(np.unique(t[f"batches{s}"])),
            best=methods[best],
            mae=dict(zip(methods, mean.tolist())),
            gain=float(mean[best] - mean[who]),
            compound_ci=interval(bootstrap),
            plate_ci=interval(pdraw),
            batch_ci=interval(bdraw) if len(batch) > 1 else None,
            donor_plate_ci=donor_intervals,
            leave_observation_batch_out=leave,
            per_feature=dict(
                zip(t["features"].tolist(), total[:, who].mean(0).tolist())
            ),
            same_budget_rival_per_feature=dict(
                zip(t["features"].tolist(), total[:, best].mean(0).tolist())
            ),
            fixed_rival_ci=np.quantile(
                bootstrap[:, best] - bootstrap[:, who], [0.025, 0.975]
            ).tolist(),
            internal_components_gain=float(np.delete(mean, who).min() - mean[who]),
            within_layout_shuffle=float(abs(f[f"shuffle{s}"][ok] - value).mean()),
            repeat_compounds=len(repeat_error),
            same_site_repeat_mae=float(np.mean(repeat_error)) if repeat_error else None,
        )
        print(
            s,
            len(ids),
            mean[who],
            methods[best],
            mean[best],
            interval(bootstrap),
            interval(pdraw),
            interval(bdraw),
            flush=True,
        )
    write(folder / "scores.json", outputs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--nuclear", action="store_true")
    a = p.parse_args()
    assessment(a.folder, a.nuclear)
