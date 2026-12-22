"""Forecast nuclear counts from early dose curves with the published PhenoPop model."""

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import platform
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import least_squares

KEY = ["site", "plate", "line", "drug", "dose"]
NAMES = [
    "phenopop/native_one",
    "phenopop/native_two",
    "phenopop/native_bic",
    "phenopop/controlled_one",
    "phenopop/controlled_two_reset",
    "phenopop/controlled_two_exposure",
]


def native_curve(dose, parameters, count, population):
    p = parameters[0] if count == 2 else 1.0
    start = count - 1
    grid = p * population(parameters[start : start + 4], dose, [24, 48])
    if count == 2:
        grid += (1 - p) * population(parameters[start + 4 : start + 8], dose, [24, 48])
    return grid


def intervals(doses, alpha, params, count, from_exposure, population):
    if count == 1:
        b, log_e = params
        growth = population([alpha, b, np.exp(log_e), 1.0], doses, [24])[:, 0]
        return growth, growth
    p, b1, log_e1, b2, log_e2 = params
    growth = np.column_stack(
        [
            population([alpha, b, np.exp(e), 1.0], doses, [24])[:, 0]
            for b, e in ((b1, log_e1), (b2, log_e2))
        ]
    )
    # Summing the mixture before taking adjacent ratios makes the unknown count at exposure cancel.
    log_g = np.log(growth)
    factors = np.stack(
        [
            np.logaddexp(
                np.log(p) + day * log_g[:, 0], np.log1p(-p) + day * log_g[:, 1]
            )
            for day in (0, 1, 2, 3)
        ]
    )
    ratios = np.exp(np.diff(factors, axis=0))
    return tuple(ratios[1:] if from_exposure else ratios[:2])


def controlled(dose, first, last, count, exposure, seed, upstream):
    positive = dose[dose > 0]
    needed = 2 if count == 1 else 5
    if (
        sum(dose == 0) != 1
        or len(np.unique(positive)) < needed
        or np.any(first <= 0)
        or np.any(last <= 0)
    ):
        return None, {
            "status": "insufficient positive doses or observed vehicle and counts"
        }
    alpha = float(np.log(last[dose == 0] / first[dose == 0]).item() / 24)
    low_e, high_e = np.log(positive.min() / 100), np.log(positive.max() * 100)
    low = [1e-6, low_e] if count == 1 else [0.01, 1e-6, low_e, 1e-6, low_e]
    high = [1, high_e] if count == 1 else [0.49, 1, high_e, 1, high_e]
    rng = np.random.default_rng(seed)
    target = np.log(last / first)

    def objective(params):
        predicted, _ = intervals(
            dose, alpha, params, count, exposure, upstream.pop_expo
        )
        return np.log(predicted) - target

    fits = []
    for _ in range(12):
        start = rng.uniform(low, high)
        # Bounds are hourly; initialize response floors over a full day's plausible survival factors.
        for idx in [0] if count == 1 else [1, 3]:
            start[idx] = np.exp(rng.uniform(np.log(0.005), 0) / 24)
        fit = least_squares(objective, start, bounds=(low, high), max_nfev=500)
        if fit.success and np.isfinite(fit.cost):
            fits.append(fit)
    if not fits:
        return None, {"status": "no converged bounded least-squares start"}
    best = min(fits, key=lambda x: x.cost)
    near = [f for f in fits if f.cost <= best.cost + 1e-6 * max(1.0, best.cost)]
    preds = np.stack(
        [
            last * intervals(dose, alpha, f.x, count, exposure, upstream.pop_expo)[1]
            for f in near
        ]
    )
    future = (
        last * intervals(dose, alpha, best.x, count, exposure, upstream.pop_expo)[1]
    )
    return future, {
        "status": "ok",
        "starts_converged": len(fits),
        "parameters": best.x.tolist(),
        "free_parameters": needed,
        "jacobian_rank": int(np.linalg.matrix_rank(best.jac)),
        "near_optimum_starts": len(near),
        "max_near_optimum_log2_range": float(np.ptp(np.log2(preds + 1), axis=0).max()),
    }


def native_options(starts):
    if starts == 200:
        return {}  # Both published defaults are taken from the verified wheel itself.
    maxiter, maxfun = {8: (250, 3500), 32: (1000, 12000)}[starts]
    return {
        "num_optim": starts,
        "optimizer_options": {
            "method": "L-BFGS-B",
            "options": {"ftol": 1e-12, "maxiter": maxiter, "maxfun": maxfun},
        },
    }


def names_for(starts):
    return (
        NAMES
        if starts == 8
        else [f"phenopop/native{starts}_{n}" for n in ("one", "two", "bic")]
    )


def native(dose, first, last, seed, upstream, starts=8):
    calls = []
    minimize = upstream.minimize

    def recorded(*args, **kwargs):
        fitted = minimize(*args, **kwargs)
        calls.append(
            {
                "parameters": len(fitted.x),
                "objective": float(fitted.fun),
                "converged": bool(fitted.success),
                "status": int(fitted.status),
                "evaluations": int(fitted.nfev),
            }
        )
        return fitted

    with tempfile.NamedTemporaryFile(suffix=".csv") as stream:
        np.savetxt(stream.name, np.stack([first, last]), delimiter=",")
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
            patch.object(upstream, "minimize", recorded),
        ):
            np.random.seed(seed)
            fitted = upstream.mixture_id(
                2,
                stream.name,
                [0, 24],
                dose,
                1,
                **native_options(starts),
            )
    values, details = [], {}
    for count in (1, 2):
        group = fitted[f"{count}_subpopulations"]
        params = group["final_parameters"]
        objective = float(group["final_fval"])
        candidate = first * native_curve(dose, params, count, upstream.pop_expo)[:, 1]
        values.append(
            candidate
            if np.isfinite(objective) and np.isfinite(candidate).all()
            else None
        )
        selected = [
            c
            for c in calls
            if c["parameters"] == len(params) and c["objective"] == objective
        ]
        details[str(count)] = {
            "objective": objective if np.isfinite(objective) else None,
            "parameters": params.tolist(),
            "selected_converged": any(c["converged"] for c in selected),
            "BIC": float(group["BIC"]) if np.isfinite(group["BIC"]) else None,
            "converged_starts": sum(
                c["converged"] for c in calls if c["parameters"] == len(params)
            ),
        }
    chosen = int(fitted["summary"]["estimated_num_populations"])
    details["bic_selected_components"] = chosen
    return values + [values[chosen - 1]], details


def groups(frame):
    for key, block in frame.groupby(KEY[:3], sort=True):
        control = block[block.dose == 0]
        for drug, positive in block[block.dose > 0].groupby("drug", sort=True):
            drug_control = control[control.drug == drug]
            use = drug_control if len(drug_control) else control
            full = pd.concat([use, positive]).sort_values("dose")
            if full.dose.duplicated().any():
                raise ValueError("Ambiguous shared vehicle or dose")
            yield [*key, drug], full


def issue(group, curve, upstream, starts=8):
    seed = int.from_bytes(
        hashlib.sha256(json.dumps(group).encode()).digest()[:4], "big"
    )
    d, a, b = (curve[k].to_numpy(dtype=float) for k in ("dose", "count24", "count48"))
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        try:
            v, report = native(d, a, b, seed, upstream, starts)
        except (ValueError, RuntimeError, IndexError, FloatingPointError) as error:
            v, report = [None] * 3, {"status": type(error).__name__ + ": " + str(error)}
        controls = {}
        for name, (n, elapsed) in zip(
            names_for(starts)[3:], ((1, False), (2, False), (2, True))
        ):
            forward, details = controlled(d, a, b, n, elapsed, seed, upstream)
            controls[name] = details
            v.append(forward)
    y = {
        key: (np.log2((p + 1) / (b + 1)).tolist() if p is not None else [None] * len(b))
        for key, p in zip(names_for(starts), v)
    }
    return {
        "group": group,
        "indices": curve.index.tolist(),
        "predict": y,
        "native": report,
        "controlled": controls,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "host": platform.node(),
    }


def collate(root, frame, starts=8):
    names = names_for(starts)
    stage = root / "phenopop" if starts == 8 else root / "phenopop" / f"native{starts}"
    cases = list(groups(frame))
    records = {}
    for p in sorted(stage.glob("shard_*.jsonl")):
        for entry in p.read_text().splitlines():
            record = json.loads(entry)
            k = tuple(record["group"])
            if k in records:
                raise ValueError("Duplicate curve receipt")
            records[k] = record
    if set(records) != {tuple(k) for k, _ in cases}:
        raise ValueError("Incomplete original PhenoPop run")
    values = [[] for _ in range(len(frame))]
    for key, obs in cases:
        rec = records[tuple(key)]
        if rec["indices"] != obs.index.tolist():
            raise ValueError("Mismatched curve order")
        for i, row in zip(
            obs.index, np.asarray([rec["predict"][k] for k in names], float).T
        ):
            values[i].append(row)
    forecasts = frame[KEY].copy()
    merged = np.asarray([np.nanmedian(v, axis=0) for v in values])
    for j, k in enumerate(names):
        forecasts[k] = merged[:, j]
    out = root / (
        "phenopop_forecasts.csv.gz"
        if starts == 8
        else f"phenopop_native{starts}_forecasts.csv.gz"
    )
    forecasts.to_csv(out, index=False, compression={"method": "gzip", "mtime": 0})
    coverage = {
        "input_sha256": hashlib.sha256(
            (root / "receiving.csv.gz").read_bytes()
        ).hexdigest(),
        "forecast_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "curves": len(cases),
        "by_site": {
            site: {n: int(np.isfinite(s[n]).sum()) for n in names}
            for site, s in forecasts.groupby("site")
        },
        "native_selected_optimizer_success": {
            str(n): sum(
                r["native"].get(str(n), {}).get("selected_converged", False)
                for r in records.values()
            )
            for n in (1, 2)
        },
        "native_bic_selected_two_components": sum(
            r["native"].get("bic_selected_components") == 2 for r in records.values()
        ),
    }
    (stage / "coverage.json").write_text(
        json.dumps(coverage, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["worker", "collect"])
    cli.add_argument("root", type=Path)
    cli.add_argument("--split", type=int, nargs=2, default=(0, 1))
    cli.add_argument("--starts", type=int, choices=[8, 32, 200], default=8)
    args = cli.parse_args()
    frame = pd.read_csv(
        args.root / "receiving.csv.gz", usecols=[*KEY, "count24", "count48"]
    )
    if args.stage == "collect":
        collate(args.root, frame, args.starts)
    else:
        import pyphenopop.mixpopid as upstream

        for i, (key, curve) in enumerate(groups(frame)):
            if i % args.split[1] == args.split[0]:
                print(
                    json.dumps(
                        issue(key, curve, upstream, args.starts), allow_nan=False
                    ),
                    flush=True,
                )
