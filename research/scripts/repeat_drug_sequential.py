"""Sequence-wide lower bounds for the blinded central-dose study family."""

import argparse
from pathlib import Path

import numpy as np
from repeat_drug_data import write_json
from repeat_drug_tabicl_data import PANELS
from repeat_drug_tabicl_score import NOMINATED
from repeat_drug_tabicl_transfer import NOMINEE


def crossed_gain(prediction, y, family, drug, nominee, alpha, draws=4000):
    families, fi = np.unique(family, return_inverse=True)
    drugs, di = np.unique(drug, return_inverse=True)
    loss = np.abs(prediction - y)
    diff = np.delete(loss - loss[nominee], nominee, axis=0)
    per_family = np.stack(
        [diff[:, fi == j].mean(1) for j in range(len(families))], axis=1
    )
    per_drug = []
    for j in range(len(drugs)):
        after = [
            diff[:, (fi == i) & (di != j)].mean(1)
            for i in range(len(families))
            if np.any((fi == i) & (di != j))
        ]
        if after:
            per_drug.append(float(np.mean(after, axis=0).min()))
    rng = np.random.default_rng(942216)
    fw = rng.multinomial(
        len(families), np.full(len(families), 1 / len(families)), size=draws
    )
    dw = rng.multinomial(len(drugs), np.full(len(drugs), 1 / len(drugs)), size=draws)
    # Bootstrap the original donor means after independently resampling chemical identities.
    gains = []
    for start in range(0, draws, 1000):
        batch = slice(start, start + 1000)
        numerator = np.zeros((len(diff), len(fw[batch])))
        denominator = np.zeros(len(fw[batch]))
        for i in range(len(families)):
            rows = fi == i
            weights = dw[batch][:, di[rows]]
            count = weights.sum(1)
            w = fw[batch, i] * np.divide(
                1.0, count, out=np.zeros_like(count, dtype=float), where=count > 0
            )
            numerator += (diff[:, rows] @ weights.T) * w
            denominator += fw[batch, i] * (count > 0)
        valid = denominator > 0
        gains.extend((numerator[:, valid] / denominator[valid]).min(0))
    return {
        "draws": draws,
        "valid_draws": len(gains),
        "one_sided_probability": alpha,
        "lower_one_sided": float(np.quantile(gains, alpha)),
        "gain": float(per_family.mean(1).min()),
        "minimum_leave_one_family_gain": min(
            float(np.delete(per_family, i, axis=1).mean(1).min())
            for i in range(len(families))
        )
        if len(families) > 1
        else None,
        "minimum_leave_one_drug_gain": min(per_drug) if per_drug else None,
    }


def main(root):
    out = root / "tabicl"
    pack = {}
    for p in PANELS:
        with (
            np.load(out / p / "scored_truth.npz") as truth,
            np.load(out / "boosting" / (p + ".npz")) as extra,
        ):
            for site in np.unique(truth["site"]):
                m = (truth["site"] == site) & ~truth["historical"]
                pack.setdefault(str(site), []).append(
                    (
                        extra["values"][:, m],
                        truth["actual"][m],
                        truth["family"][m],
                        truth["drug"][m],
                    )
                )
            trees = extra["names"].tolist()
    report = {}
    with (
        np.load(out / "transfer/forecasts.npz") as transfer,
        np.load(out / "boosting/calibrated.npz") as xt,
    ):
        base = transfer["names"].tolist()
        for s, parts in pack.items():
            arrays = np.concatenate([p[0] for p in parts], axis=1)
            y, f, d = [np.concatenate([p[j] for p in parts]) for j in (1, 2, 3)]
            mask = transfer["site"] == s
            for z in (transfer, xt):
                if not (
                    np.array_equal(z["family"][mask], f)
                    and np.array_equal(z["drug"][mask], d)
                ):
                    raise ValueError("Held panels differ")
            strict = transfer["strictly_new"][mask]
            for name, ids, values in [
                (
                    NOMINATED,
                    base[:55] + trees,
                    np.r_[transfer["values"][:55, mask], arrays],
                ),
                (
                    NOMINEE,
                    base + trees + xt["names"].tolist(),
                    np.r_[transfer["values"][:, mask], arrays, xt["values"][:, mask]],
                ),
            ]:
                for tag, group in [
                    ("strict", strict),
                    ("site_naive", np.ones(len(y), bool)),
                ]:
                    args = (
                        values[:, group],
                        y[group],
                        f[group],
                        d[group],
                        ids.index(name),
                        0.05 / (3 * 4) / 2 / 3,
                    )
                    result = crossed_gain(*args)
                    if result["lower_one_sided"] > 0:
                        result = crossed_gain(*args, draws=30000)
                    report.setdefault(s, {}).setdefault(name, {})[tag] = result
    write_json(out / "sequential.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
