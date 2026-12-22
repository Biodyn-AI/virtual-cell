"""Nominate, seal and evaluate fixed MCF10A-GM concentration interpolation forecasts."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

SITES = ("Broad", "DToxS", "NeuroLINCS")
DEV = ("A2017", "A2019", "B2019", "C2019")
PUBLIC = (
    "tabicl_geometry",
    "boosted",
    "tabdpt",
    "kumo_small",
    "kumo_medium",
    "kumo_large",
)
CANDIDATES = (
    "pooled/local_linear",
    "pooled/donor_curvature",
    "pooled/local_weight_donor",
    "pooled/local_weight_shifted",
    "curvature_and_tabicl",
)
TAIL = 0.05 / (22 * 23)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, payload):
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != text:
        raise ValueError("An existing result differs: " + str(path))
    if not path.exists():
        path.write_text(text)


def read_bank(root, site, external):
    files = [root / "features" / (site + ".npz")]
    with np.load(files[0]) as z:
        ids = z["source_row"]
        y = z["y"]
        drug = z["drug"]
        repeat = z["repeat"]
        if external and not np.isnan(y).all():
            raise ValueError("External outcome present before release")
    methods = {}
    for stage in ("native", "tabicl", *(("classical", *PUBLIC) if external else ())):
        p = root / "parts" / f"{site}_{stage}.npz"
        files.append(p)
        with np.load(p) as z:
            names = z["names"].tolist()
            v = z["values"]
            if (
                not np.array_equal(ids, z["ids"])
                or set(names) & set(methods)
                or len(set(names)) != len(names)
                or v.shape != (len(ids), len(names))
                or not np.isfinite(v).all()
            ):
                raise ValueError(f"Incomplete or duplicated method in {p}")
            methods.update(zip(names, v.T))
    methods["curvature_and_tabicl"] = (
        methods["pooled/local_weight_donor"] + methods["tabicl/direct/median"]
    ) / 2
    if external:
        direct = [
            methods[k + "/direct/median"] for k in ("tabicl", "tabdpt", "kumo_large")
        ]
        methods["public_three_medians"] = np.mean(direct, axis=0)
        methods["direct_residual_public_median"] = np.median(
            [
                *direct,
                *[
                    methods[k + "/residual/median"]
                    for k in ("tabicl", "tabdpt", "kumo_large")
                ],
            ],
            axis=0,
        )
        methods["curvature_and_public_three"] = (
            methods["pooled/local_weight_donor"] + methods["public_three_medians"]
        ) / 2
    return ids, methods, y, drug, repeat, files


def loss_grid(values, y, drug, series):
    arrays = []
    for run in sorted(set(series)):
        rows = []
        for compound in sorted(set(drug)):
            mask = (series == run) & (drug == compound)
            if not mask.any():
                raise ValueError("Missing complete drug comparison for uncertainty")
            rows.append(np.mean(abs(values[mask] - y[mask, None]), axis=0))
        arrays.append(rows)
    return np.asarray(arrays)


def nominate(root):
    errors = {}
    files = {}
    for fold in DEV:
        _, pred, y, drug, rep, paths = read_bank(root, fold, False)
        by = {}
        for name, value in pred.items():
            f = pd.DataFrame({"drug": drug, "repeat": rep, "error": abs(value - y)})
            by[name] = float(
                f.groupby(["repeat", "drug"])
                .error.mean()
                .groupby(level=0)
                .mean()
                .mean()
            )
        errors[fold] = by
        files.update({str(f.relative_to(root)): sha(f) for f in paths})
    # Hold out the entire Harvard operator/year protocol. Plate counts differ across operators.
    ratios = {
        k: [e[k] / e["pooled/local_linear"] for e in errors.values()]
        for k in CANDIDATES
    }
    selected = min(CANDIDATES, key=lambda k: (max(ratios[k]), np.mean(ratios[k]), k))
    report = {
        "nominee": selected,
        "candidates": list(CANDIDATES),
        "ratios_to_linear": ratios,
        "errors": errors,
        "files": files,
    }
    write(root / "nomination.json", report)
    return report


def count_from_gr(gr, control, start):
    if (
        (start <= 0).any()
        or (control <= start).any()
        or not np.isfinite(control).all()
        or not np.isfinite(start).all()
    ):
        raise ValueError(
            "A positive untreated growth denominator is needed for the count inverse"
        )
    # GR = -1 is the limiting observation at zero count; unconstrained rivals can predict below it.
    power = np.log2(control / start)
    return start * np.maximum(np.asarray(gr) + 1.0, 0.0) ** power


def seal(root, source):
    from repeat_mcf10a_dose_sources import validate_forecasts

    report = nominate(root)
    nominee = report["nominee"]
    target = pd.read_csv(source / "targets.csv", float_precision="round_trip")
    pieces = []
    source_ids = []
    names = None
    paths = [
        root / "nomination.json",
        root / "frozen_plan.md",
        root / "model_provenance.json",
        root / "grcalculator/forecasts.npz",
        root / "grcalculator/coverage.json",
    ]
    provenance = json.loads((root / "model_provenance.json").read_text())
    for name, expected in provenance["source_files"].items():
        if sha(root / name) != expected:
            raise ValueError("Archived model program changed")
        paths.append(root / name)
    paths += [root / k for k in report["files"]]
    for lab in SITES:
        ids, bank, _, _, _, used = read_bank(root, lab, True)
        paths.extend(used)
        if names is None:
            names = sorted(bank)
        if sorted(bank) != names:
            raise ValueError("Unequal receiving method registry")
        source_ids.extend(ids)
        pieces.append(np.column_stack([bank[n] for n in names]))
    if set(source_ids) != set(target.source_row) or len(source_ids) != len(target):
        raise ValueError("Changed receiving sample")
    reorder = pd.Index(source_ids).get_indexer(target.source_row)
    estimates = np.vstack(pieces)[reorder]
    with np.load(root / "grcalculator/forecasts.npz") as z:
        ix = pd.Index(z["ids"]).get_indexer(target.source_row)
        if (ix < 0).any() or len(set(ix)) != len(target):
            raise ValueError("Native GR fit missed cells")
        names += [str(v) for v in z["names"]]
        estimates = np.column_stack([estimates, z["values"][ix]])
    payload = {
        "source_row": target.source_row.to_numpy(),
        "names": np.asarray(names),
        "values": estimates.T,
        "counts": count_from_gr(
            estimates.T, target.control.to_numpy(), target.time0.to_numpy()
        ),
    }
    validate_forecasts(payload, set(target.source_row), nominee)
    bank_file = root / "forecasts.npz"
    if bank_file.exists():
        with np.load(bank_file) as z:
            if any(not np.array_equal(z[k], v) for k, v in payload.items()):
                raise ValueError("A prior forecast differs")
    else:
        np.savez_compressed(bank_file, **payload)
    paths.append(bank_file)
    write(
        root / "f22_joint_numeric_seal.json",
        {
            "nominee": nominee,
            "forecast": bank_file.name,
            "source_registry_sha256": sha(source / "frozen_source_registry.json"),
            "files": {str(p.relative_to(root)): sha(p) for p in paths},
            "methods": len(names),
            "sites": list(SITES),
            "held_rows": len(target),
            "gr_values_below_minus_one": int((estimates < -1).sum()),
        },
    )


def multinomial(n):
    rows = []
    probs = []
    for bars in itertools.combinations(range(2 * n - 1), n - 1):
        counts = np.diff([-1, *bars, 2 * n - 1]) - 1
        rows.append(counts / n)
        probs.append(
            math.factorial(n)
            / math.prod(math.factorial(int(c)) for c in counts)
            / (n**n)
        )
    return np.asarray(rows), np.asarray(probs)


def quantum(v, p, levels):
    order = np.argsort(v, kind="stable")
    cdf = np.cumsum(p[order])
    return v[order[np.minimum(len(order) - 1, np.searchsorted(cdf, levels))]].tolist()


def compare_losses(names, nominee, by, resample_series=False):
    runs, n, m = by.shape
    w, p = multinomial(n)
    if resample_series:
        v, pr = multinomial(runs)
    else:
        v, pr = np.full((1, runs), 1 / runs), np.ones(1)
    draws = np.concatenate([w @ np.einsum("i,ijk->jk", ww, by) for ww in v])
    mass = np.concatenate([p * pp for pp in pr])
    point = by.mean(axis=(0, 1))
    i = names.index(nominee)
    compete = np.arange(m) != i
    j = np.flatnonzero(compete)[np.argmin(point[compete])]
    delta = draws - draws[:, i, None]
    gain = delta[:, compete].min(axis=1)
    adj, low, l95, h95 = quantum(gain, mass, [TAIL / 3, TAIL, 0.025, 0.975])
    return {
        "rank": int(1 + (point < point[i] - 1e-12).sum()),
        "methods": len(names),
        "mae": float(point[i]),
        "best": names[j],
        "best_mae": float(point[j]),
        "gain": float(point[j] - point[i]),
        "gain_interval_95": [l95, h95],
        "lower_adjusted": low,
        "lower_any_two_of_three": adj,
        "weight_patterns": len(mass),
        "ordered_draws": (n**n) * (runs**runs if resample_series else 1),
        "scores": {
            k: {
                "mae": float(point[l]),
                "gain": float(point[l] - point[i]),
                "interval_95": quantum(delta[:, l], mass, [0.025, 0.975]),
            }
            for l, k in enumerate(names)
        },
    }


def physical_reference(frame, gr, count):
    runs = list(frame["repeat"].unique())
    if len(runs) != 2:
        return {"available": False, "series": len(runs)}
    f = frame.copy()
    f["forecast_gr"], f["forecast_count"] = gr, count
    tables = []
    for left, right in ((runs[0], runs[1]), (runs[1], runs[0])):
        here = f[f["repeat"].eq(left)]
        peer = f[f["repeat"].eq(right)][["drug", "dose", "gr", "count"]].rename(
            columns={"gr": "peer_gr", "count": "peer_count"}
        )
        both = here.merge(peer, on=["drug", "dose"], validate="one_to_one")
        if not both.empty:
            both["peer_projected_count"] = count_from_gr(
                both.peer_gr.to_numpy(), both.control.to_numpy(), both.time0.to_numpy()
            )
            tables.append(both)
    if not tables:
        return {"available": False, "series": 2}
    paired = pd.concat(tables)
    out = {
        "available": True,
        "paired_rows": len(paired),
        "total_rows": len(f),
        "physical_series": sorted(f.source_repeat.unique()),
    }
    for endpoint, measured in [
        ("gr", "peer_gr"),
        ("count", "peer_count"),
        ("count", "peer_projected_count"),
    ]:
        values = paired[["forecast_" + endpoint, measured]].to_numpy()
        grid = loss_grid(
            values,
            paired[endpoint].to_numpy(),
            paired.drug.to_numpy(),
            paired["repeat"].to_numpy(),
        )
        out[measured] = compare_losses(["nominee", "measured_peer"], "nominee", grid)
    return out


def score(root, source):
    sealfile = root / "f22_joint_numeric_seal.json"
    seal = json.loads(sealfile.read_text())
    physical = json.loads((source / "f22_physical_release.json").read_text())
    if physical["joint_forecast_sha256"] != sha(sealfile) or physical[
        "held_outcomes_sha256"
    ] != sha(source / "held_outcomes.csv"):
        raise ValueError("Sources differ from the sealed joint forecast")
    for p, h in seal["files"].items():
        if sha(root / p) != h:
            raise ValueError("Frozen dependency changed: " + p)
    q = pd.read_csv(source / "held_outcomes.csv", float_precision="round_trip")
    with np.load(root / seal["forecast"]) as z:
        q = (
            q.set_index("source_row", verify_integrity=True)
            .loc[z["source_row"]]
            .reset_index()
        )
        fields = {"gr": z["values"].T, "count": z["counts"].T}
        names = z["names"].tolist()
    nominee = seal["nominee"]
    chosen = names.index(nominee)
    all_sites = {}
    for lab in SITES:
        report = {}
        groups = {"all": q.site.eq(lab)}
        for rep in q.loc[groups["all"], "repeat"].unique():
            groups[str(rep)] = groups["all"] & q["repeat"].eq(rep)
        for group, mask in groups.items():
            f = q[mask]
            out = {
                "groups": len(f),
                "drugs": f.drug.nunique(),
                "series": sorted(f.source_repeat.unique()),
            }
            out["raw_gr_inverse_disagreement"] = {
                "mean": float(
                    np.mean(
                        abs(
                            count_from_gr(
                                f.gr.to_numpy(),
                                f.control.to_numpy(),
                                f.time0.to_numpy(),
                            )
                            - f["count"]
                        )
                    )
                ),
                "max": float(
                    np.max(
                        abs(
                            count_from_gr(
                                f.gr.to_numpy(),
                                f.control.to_numpy(),
                                f.time0.to_numpy(),
                            )
                            - f["count"]
                        )
                    )
                ),
            }
            for endpoint, est in fields.items():
                target = f[endpoint].to_numpy()
                pred = est[mask]
                errors = loss_grid(
                    pred, target, f.drug.to_numpy(), f["repeat"].to_numpy()
                )
                summary = compare_losses(names, nominee, errors)
                same = np.max(abs(pred - pred[:, chosen, None]), axis=0) <= 1e-12
                summary["equal_forecasts"] = [
                    n for n, eq in zip(names, same) if eq and n != nominee
                ]
                if same.sum() > 1 and (~same).any():
                    keep = ~same
                    keep[chosen] = True
                    summary["distinct_only"] = compare_losses(
                        [k for k, take in zip(names, keep) if take],
                        nominee,
                        errors[:, :, keep],
                    )
                if lab == "NeuroLINCS" and group == "all":
                    summary["resample_physical_series"] = compare_losses(
                        names, nominee, errors, True
                    )
                summary["omit_drug"] = {}
                for j, drug in enumerate(sorted(set(f.drug))):
                    points = errors[:, np.arange(errors.shape[1]) != j, :].mean(
                        axis=(0, 1)
                    )
                    summary["omit_drug"][drug] = {
                        n: float(v) for n, v in zip(names, points)
                    }
                out[endpoint] = summary
            # Some drugs share control and baseline counts, and one drug can span distinct references.
            # Remove each observed denominator group, then restore the registered weighting on the rest.
            controls = f.groupby(["control", "time0"], sort=True).ngroup().to_numpy()
            if len(set(controls)) > 1:
                out["omit_control_group"] = {}
                for c in np.unique(controls):
                    keep = controls != c
                    remaining = f[keep]
                    denom = f[~keep].iloc[0]
                    table = pd.DataFrame(
                        abs(
                            fields["gr"][mask][keep] - remaining.gr.to_numpy()[:, None]
                        ),
                        columns=names,
                    )
                    table["series"] = remaining["repeat"].to_numpy()
                    table["drug"] = remaining.drug.to_numpy()
                    error = (
                        table.groupby(["series", "drug"])
                        .mean()
                        .groupby(level=0)
                        .mean()
                        .mean()
                    )
                    out["omit_control_group"][str(c)] = {
                        "removed": int((~keep).sum()),
                        "control": float(denom.control),
                        "time0": float(denom.time0),
                        "scores": error.to_dict(),
                    }
            report[group] = out
        mask = q.site.eq(lab)
        report["physical_reference"] = physical_reference(
            q[mask], fields["gr"][mask, chosen], fields["count"][mask, chosen]
        )
        all_sites[lab] = report
    write(
        root / "scores.json",
        {"nominee": nominee, "family_tail": TAIL, "sites": all_sites},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("stage", choices=["nominate", "seal", "score"])
    a = p.parse_args()
    if a.stage == "nominate":
        nominate(a.root)
    elif a.stage == "seal":
        seal(a.root, a.source)
    else:
        score(a.root, a.source)
