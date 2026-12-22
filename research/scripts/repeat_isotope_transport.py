"""Estimate a probability-conserving redistribution of molecules between labeled carbon counts."""

import argparse
import json
from pathlib import Path
import numpy as np
from repeat_channels import chart, transport, unit


def transition(origin, measured):
    """Couple cumulative mass in order on the carbon-count axis, with identity for unobserved origins."""
    a, b = unit(origin), unit(measured)
    if a.shape != b.shape:
        raise ValueError("Both spectra must use the same isotope bins")
    ae, be = np.cumsum(a), np.cumsum(b)
    al, bl = np.r_[0.0, ae[:-1]], np.r_[0.0, be[:-1]]
    mass = np.maximum(
        0, np.minimum(ae[:, None], be[None, :]) - np.maximum(al[:, None], bl[None, :])
    )
    return np.divide(mass, a[:, None], out=np.eye(len(a)), where=a[:, None] > 1e-14)


def project(row, anchors):
    reference = unit(row["reference"])
    q = unit(reference[1:])
    n = len(q)
    zero = row["zero"]
    predicted = []
    weights = []
    chem = []
    for a in anchors:
        ac = unit(a["reference"])
        control = transport(unit(ac[1:]), n)
        treated = transport(unit(a["observed"][1:]), n)
        predicted.append(q @ transition(control, treated))
        distance = (
            abs(control - q).sum() / 2
            + abs((zero - reference[0]) - (a["zero"] - ac[0])) / 2
        )
        w = np.exp(-4 * distance)
        weights.append(w)
        chem.append(
            w
            * (
                1
                + 6 * (a["class"] == row["class"])
                + 55 * (a["skeleton"] == row["skeleton"])
            )
            * (1 + 2 * (len(ac) == len(reference)))
        )
    generic, _, _ = chart(row, anchors)
    conditional = {
        "transport": unit(weights) @ predicted,
        "chemical_transport": unit(chem) @ predicted,
        "relative_bin_log": generic["kernel_log"],
    }
    return {k: np.r_[zero, (1 - zero) * unit(v)] for k, v in conditional.items()}


def study(source, earlier):
    inputs = json.loads((source / "inputs.json").read_text())
    measured = json.loads((source / "outcomes.json").read_text())
    published = json.loads(earlier.read_text())
    sites = {}
    levels = np.linspace(0, 1, 5)
    for site, entry in inputs.items():
        rows = entry["panel"]
        anchors = [k for k in sorted(rows) if rows[k]["role"] == "anchor"]
        methods = ("transport", "chemical_transport")
        error = np.zeros((len(methods), len(levels)))
        for k in anchors:
            trial = project(rows[k], [rows[a] for a in anchors if a != k])
            y = unit(rows[k]["observed"])
            for i, method in enumerate(methods):
                for j, w in enumerate(levels):
                    pred = w * trial[method] + (1 - w) * trial["relative_bin_log"]
                    error[i, j] += 0.5 * abs(y - pred).sum()
        idx = np.unravel_index(error.argmin(), error.shape)
        picked, w = methods[idx[0]], levels[idx[1]]
        losses = published[site]["loss_by_pool"]
        for k, old in losses.items():
            forecasts = project(rows[k], [rows[a] for a in anchors])
            y = np.r_[
                rows[k]["zero"],
                (1 - rows[k]["zero"]) * unit(measured[site]["panel"][k]),
            ]
            for method in methods:
                forecasts["half_" + method] = 0.5 * (
                    forecasts[method] + forecasts["relative_bin_log"]
                )
            forecasts["calibrated_transport"] = (
                w * forecasts[picked] + (1 - w) * forecasts["relative_bin_log"]
            )
            old.update(
                {method: 0.5 * abs(v - y).sum() for method, v in forecasts.items()}
            )
        names = sorted(next(iter(losses.values())))
        mat = np.array([[v[m] for m in names] for v in losses.values()])
        avg = mat.mean(0)
        rng = np.random.default_rng(20261207)
        draws = mat[rng.integers(len(mat), size=(12000, len(mat)))].mean(1)
        reports = {}
        for name in (
            "transport",
            "chemical_transport",
            "half_transport",
            "half_chemical_transport",
            "calibrated_transport",
        ):
            j = names.index(name)
            rivals = np.arange(len(names)) != j
            gain = draws[:, rivals].min(1) - draws[:, j]
            reports[name] = dict(
                error=avg[j],
                rank=int((avg < avg[j] - 1e-10).sum() + 1),
                gain=avg[rivals].min() - avg[j],
                ci95=np.quantile(gain, [0.025, 0.975]).tolist(),
            )
        sites[site] = dict(
            anchor_choice=picked,
            weight=float(w),
            comparisons=reports,
            best=names[int(avg.argmin())],
            mean_tv=dict(zip(names, avg.tolist())),
            loss_by_pool=losses,
        )
    return sites


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("earlier", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(study(a.source, a.earlier), indent=2) + "\n")
