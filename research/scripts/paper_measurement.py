"""Paired information contrasts at fixed query rows, studies 1130 and 1131."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts import citrate1130_trial as trial
from scripts import live1131_fit as fit
from scripts.live1131_score import group_loss


def read(path):
    return json.loads(Path(path).read_bytes())


def check(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Changed archive {path}")


def paired(before, after):
    """Equal-unit paired loss contrast with an omission range."""
    b, a = np.asarray(before, float), np.asarray(after, float)
    if (
        b.ndim != 1
        or a.shape != b.shape
        or not len(a)
        or not np.isfinite([a, b]).all()
        or np.min([a, b]) < 0
    ):
        raise ValueError("Invalid paired unit loss")

    def gain(x, y):
        return 100 * (1 - y / x) if x > 0 else None

    omit = [gain(b.sum() - x, a.sum() - y) for x, y in zip(b, a)]
    defined = [x for x in omit if x is not None]
    return {
        "n": len(a),
        "before": b.mean(),
        "after": a.mean(),
        "wins": int((a < b).sum()),
        "difference": (b - a).mean(),
        "gain_pct": gain(b.mean(), a.mean()),
        "omit_gain_pct": [min(defined), max(defined)]
        if len(defined) == len(a)
        else None,
    }


def pilot_masks(groups, clocks, fold, size, start=3):
    if size not in (1, 2, 4) or start < 3 or start + size > 7:
        raise ValueError("Unsupported pilot window")
    train, test = fit.split(groups, clocks, fold)
    return train & (clocks >= start) & (clocks < start + size), test


def pilot(rows, source, task, size, direct, start=3):
    held = rows["clock"] >= 7
    query = fit.design(rows["x"][held], rows["direction"][held], task)
    xs, ys = fit.training(source, source["clock"] >= 3, task)
    models = ("model", "linear")
    forecasts = {
        kind + "_" + key: np.full(len(query), np.nan)
        for key in models
        for kind in ("local", "pooled")
    }
    counts = []
    for fold in range(3):
        train, hold = pilot_masks(rows["group"], rows["clock"], fold, size, start)
        sel = np.repeat(hold[held], direct["model"].shape[1])
        xl, yl = fit.training(rows, train, task)
        counts.append(len(yl) // direct["model"].shape[1])
        local = fit.learn(xl, yl, query[sel], fit.weights(len(yl)), task)
        joint = fit.learn(
            np.vstack([xs, xl]),
            np.r_[ys, yl],
            query[sel],
            fit.weights(len(ys), len(yl)),
            task,
        )
        for key in models:
            forecasts["local_" + key][sel] = local[key]
            forecasts["pooled_" + key][sel] = joint[key]
    for key in models:
        forecasts["adapt_" + key] = (
            0.1 * direct[key].ravel()
            + 0.5 * forecasts["local_" + key]
            + 0.4 * forecasts["pooled_" + key]
        )
    return {k: v.reshape(direct["model"].shape) for k, v in forecasts.items()}, counts


def live(root, archive=None, tasks=("area", "motion", "link")):
    meta = read("results/live1131_summary.json")
    for key in ("issued.sha256", "scores.json"):
        check(root / key, meta["sha256"][key])
    original = read(root / "scores.json")
    pins = dict(
        line.split()[::-1] for line in (root / "issued.sha256").read_text().splitlines()
    )
    sites = {s: fit.load(root, s) for s in fit.SITES}
    output = {}
    for site, rows in sites.items():
        src = sites[next(k for k in sites if k != site)]
        use = rows["clock"] >= 7
        fields, groups = rows["field"][use], rows["group"][use]
        first = np.unique(fields, return_index=True)[1]
        blocks = groups[first] if site == "Colorado" else np.unique(groups)
        for task, col in [("area", [0]), ("motion", [1, 2]), ("link", [3])]:
            if task not in tasks:
                continue
            key = f"{site}_{task}.npz"
            check(root / key, pins[key])
            truth = rows["target"][use][:, col]
            with np.load(root / key) as issued:
                for k in ("field", "clock", "index", "group"):
                    np.testing.assert_array_equal(rows[k][use], issued[k])
                names, pred = issued["names"].tolist(), issued["pred"]
            old = original[site][task]
            loss = group_loss(fields, groups, truth, pred, site)
            if names != list(old["losses"]):
                raise ValueError("Column order changed")
            np.testing.assert_allclose(loss, old["by_unit"], rtol=0, atol=1e-12)
            direct = {
                k: pred[:, :, names.index("direct_" + k)] for k in ("model", "linear")
            }
            base = loss[:, names.index("direct_model")]
            report = {
                "test": int(np.isfinite(truth).all(1).sum()),
                "units": len(blocks),
                "baseline": base.mean(),
                "reference": old["adapt"]["best_loss"],
                "simple": loss[:, names.index("direct_" + old["reference"])].mean(),
                "linear": loss[:, names.index("direct_linear")].mean(),
                "pilots": {},
            }
            windows = [(4, 3), (1, 3), (2, 3)] if archive is None else [(1, 3), (2, 3)]
            if archive is not None and task == "area":
                windows.extend([(1, 6), (2, 5)])
            for size, start in windows:
                new, counts = pilot(rows, src, task, size, direct, start)
                scores = {}
                for name, f in new.items():
                    if not np.isfinite(f).all():
                        raise ValueError("Unassigned prediction")
                    if size == 4:
                        np.testing.assert_allclose(
                            f, pred[:, :, names.index(name)], atol=1e-11, rtol=0
                        )
                    scores[name] = group_loss(
                        fields, groups, truth, f[:, :, None], site
                    )[:, 0]
                adapted = scores["adapt_model"]
                kept = [blocks != j for j in np.unique(blocks)]
                summary = {
                    "pilot_counts": counts,
                    "gain": paired(base, adapted),
                    "over_local": paired(scores["local_model"], adapted),
                    "over_linear": paired(scores["adapt_linear"], adapted),
                    "losses": {k: v.tolist() for k, v in scores.items()},
                    "drop_block_pct": [
                        paired(base[k], adapted[k])["gain_pct"] for k in kept
                    ],
                }
                if archive is not None:
                    if start == 3:
                        first_run = read("results/paper_live.json")[site + "/" + task][
                            "pilots"
                        ][str(size)]
                        for k, values in summary["losses"].items():
                            np.testing.assert_allclose(
                                values, first_run["losses"][k], rtol=0, atol=1e-12
                            )
                    path = archive / f"{site}_{task}_{start}_{size}.npz"
                    np.savez_compressed(path, **new)
                    summary["bank"] = {path.name: sha256(path.read_bytes()).hexdigest()}
                report["pilots"][str(size) if start == 3 else "late_" + str(size)] = (
                    summary
                )
                print(site, task, size, start, summary["gain"]["gain_pct"], flush=True)
            output[site + "/" + task] = report
    return output


def tv(p, q):
    return abs(p - q).sum(axis=1) / 2


def isotope_diagnostics(free, conditional, truth):
    for arr in (free, conditional, truth):
        if (
            arr.shape != truth.shape
            or not np.isfinite(arr).all()
            or arr.min() < -1e-12
            or not np.allclose(arr.sum(1), 1, atol=1e-10, rtol=0)
        ):
            raise ValueError("Bad composition")
    if not np.allclose(conditional[:, 0], truth[:, 0], atol=1e-10, rtol=0):
        raise ValueError("Measured total changed")

    def shape(x):
        m = x[:, 1:].sum(1, keepdims=True)
        if np.any(m <= 0):
            raise ValueError("Undefined conditional shape")
        return x[:, 1:] / m

    # Collapsing all labeled channels gives the absolute mass error, a TV lower bound.
    floor = abs(free[:, 0] - truth[:, 0])
    fixed = np.c_[truth[:, 0], (1 - truth[:, [0]]) * shape(free)]
    excess = tv(free, truth) - floor
    if np.min(excess) < -1e-10:
        raise ValueError("TV bound failed")
    return {
        "free": tv(free, truth),
        "total_floor": floor,
        "excess": excess.clip(0),
        "mass_adjusted": tv(fixed, truth),
        "measured": tv(conditional, truth),
        "shape_free": tv(shape(free), shape(truth)),
        "shape_measured": tv(shape(conditional), shape(truth)),
    }


def citrate(base):
    freeze = read("results/citrate1130_freeze.json")
    inputs = read("results/citrate1130_precursors.json")["entries"]
    issued = read("results/citrate1130_issued.json")["entries"]
    reference = read("results/citrate1130.json")
    report = {}
    for lab in trial.FRESH:
        groups, panel = trial.read(lab, base / trial.CITRATE, freeze["pins"], True)
        valid, x, _ = panel["lactate"]
        eligible, y, _ = panel["citrate"]
        both = valid & eligible
        truth = y[valid[eligible]]
        key = lab + "/lactate"
        direct = trial.model.dilute(x, freeze["fits"][lab]["alpha"])
        free = np.c_[direct[:, 0], trial.model.anchor(np.c_[x, direct[:, 1:].sum(1)])]
        conditional = trial.model.anchor(np.c_[x[eligible[valid]], truth[:, 1:].sum(1)])
        for bank, pred in ((inputs, free), (issued, conditional)):
            if trial.digest_arrays([pred]) != bank[key]["forecasts"]["new"]:
                raise ValueError("Forecast digest mismatch")
        losses = isotope_diagnostics(
            free[eligible[valid]], np.c_[truth[:, 0], conditional], truth
        )
        units = groups[both] if lab == "Melbourne" else np.arange(len(truth))
        by_unit = {
            k: np.array([v[units == j].mean() for j in np.unique(units)])
            for k, v in losses.items()
        }
        for name, field in [("free", "precursors"), ("measured", "conditional")]:
            old = reference[field]["comparisons"]["primary/" + lab]
            np.testing.assert_allclose(
                by_unit[name].mean(), old["loss"]["new"], rtol=0, atol=1e-12
            )
        report[lab] = {
            "n": len(truth),
            "groups": len(set(groups[both])),
            "means": {k: v.mean() for k, v in by_unit.items()},
            "comparisons": {
                k: paired(by_unit[a], by_unit[b])
                for k, a, b in [
                    ("total", "free", "measured"),
                    ("rescale", "free", "mass_adjusted"),
                    ("refit", "mass_adjusted", "measured"),
                    ("shape", "shape_free", "shape_measured"),
                ]
            },
        }
    return report


def study_means(items):
    return {k: float(np.mean([x[k] for x in items])) for k in items[0]}


def development(base):
    freeze = read("results/citrate1130_freeze.json")
    inputs = read("results/citrate1130_precursors.json")["entries"]
    issued = read("results/citrate1130_issued.json")["entries"]
    reference = read("results/citrate1130.json")
    studies = {}
    for lab, key, x, y, groups in trial.development(base, freeze["pins"]):
        instrument = lab == "McGill"
        direct = trial.model.dilute(x[:, :9], freeze["fits"][lab]["alpha"], instrument)
        free = np.c_[
            direct[:, 0],
            trial.model.anchor(np.c_[x[:, :9], direct[:, 1:].sum(1)], instrument),
        ]
        conditional = trial.model.anchor(x, instrument)
        for bank, pred in [(inputs, free), (issued, conditional)]:
            if trial.digest_arrays([pred]) != bank[key]["forecasts"]["new"]:
                raise ValueError("Forecast digest mismatch")
        truth = np.c_[1 - x[:, 9], y]
        losses = isotope_diagnostics(free, np.c_[truth[:, 0], conditional], truth)
        weights = trial.prior.study_weights(groups)
        studies.setdefault(lab, {})[key] = {
            "rows": len(groups),
            "strata": len(set(groups)),
            "means": {k: float(v @ weights) for k, v in losses.items()},
        }
    program = {
        lab: study_means([x["means"] for x in blocks.values()])
        for lab, blocks in studies.items()
    }
    if len(program) != 5 or sum(len(s) for s in studies.values()) != 10:
        raise ValueError("Incomplete development panel")
    combined = study_means(list(program.values()))
    for lab, loss in dict(program, shared=combined).items():
        for name, field in [("free", "precursors"), ("measured", "conditional")]:
            old = reference[field]["comparisons"]["development/" + lab]
            np.testing.assert_allclose(
                loss[name], old["loss"]["new"], atol=1e-12, rtol=0
            )
    return {"blocks": studies, "programs": program, "shared": combined, "undefined": 0}


if __name__ == "__main__" and sys.argv[1] == "timing":
    _, root, archive, label = sys.argv[1:]
    folder = Path(archive)
    folder.mkdir(exist_ok=True, parents=True)
    tasks = {"area": ["area"], "secondary": ["motion", "link"]}[label]
    estimates = live(Path(root), folder, tasks)
    Path(f"results/paper_pilots_{label}.json").write_text(
        json.dumps(estimates, indent=2, allow_nan=False) + "\n"
    )
elif __name__ == "__main__":
    method, folder = sys.argv[1:]
    report = {"live": live, "development": development, "citrate": citrate}[method](
        Path(folder)
    )
    Path(f"results/paper_{method}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
