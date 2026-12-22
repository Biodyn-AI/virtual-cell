"""Use the published multi-replicate likelihood on three directly matched biological runs."""

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
from repeat_replicate_growth_phenopop import GROUP, digest
from repeat_sparse_growth_phenopop import native_curve

KINDS = ("one", "two", "bic")


def inputs(curves):
    ordered = sorted(curves, key=lambda c: c["curve"][-2])
    if len(ordered) != 3 or len({c["curve"][-2] for c in ordered}) != 3:
        raise ValueError("Three distinct biological runs required")
    dose = ordered[0]["dose"]
    if (
        len(dose) != 3
        or dose[0] != 0
        or any(c["dose"] != dose or c["wells"] != [6, 1, 1] for c in ordered)
    ):
        raise ValueError("Different dose support or physical control count")
    matrix = np.stack([[c[k] for c in ordered] for k in ("count24", "count48")])
    return np.asarray(dose, float), [c["curve"][-2] for c in ordered], matrix


def fit(curves, engine):
    d, runs, x = inputs(curves)
    group = curves[0]["curve"][:-2] + [curves[0]["curve"][-1]]
    seed = int.from_bytes(
        hashlib.sha256(json.dumps([group, runs]).encode()).digest()[:4], "big"
    )
    calls = []
    minimize = engine.minimize

    def native_minimize(*args, **kwargs):
        solution = minimize(*args, **kwargs)
        calls.append((len(solution.x), float(solution.fun), bool(solution.success)))
        return solution

    out = {
        "group": group,
        "runs": runs,
        "dose": d.tolist(),
        "seed": seed,
        "early_physical_means": x.tolist(),
        "num_replicates": 3,
        "starts": 200,
        "native": {},
    }
    with tempfile.NamedTemporaryFile(suffix=".csv") as stream:
        np.savetxt(stream.name, x.reshape(2 * 3, len(d)), delimiter=",")
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
            patch.object(engine, "minimize", native_minimize),
        ):
            np.random.seed(seed)
            estimates = engine.mixture_id(2, stream.name, [0, 24], d, 3)
    pred = []
    for n in (1, 2):
        model = estimates[f"{n}_subpopulations"]
        par = model["final_parameters"]
        obj = float(model["final_fval"])
        multiple = native_curve(d, par, n, engine.pop_expo)[:, 1]
        late = x[0] * multiple[None, :]
        rates = np.log2((late.mean(0) + 1) / (x[1].mean(0) + 1))
        if not (np.isfinite(obj) and np.isfinite(rates).all()):
            raise ValueError("Nonfinite native result")
        pred.append(rates.tolist())
        out["native"][str(n)] = {
            "objective": obj,
            "parameters": par.tolist(),
            "BIC": float(model["BIC"]),
            "selected_converged": any(
                k == len(par) and score == obj and ok for k, score, ok in calls
            ),
            "converged_starts": sum(k == len(par) and ok for k, score, ok in calls),
        }
    choice = int(estimates["summary"]["estimated_num_populations"])
    out["bic_selected_components"] = choice
    out["forecasts"] = dict(zip(KINDS, [*pred, pred[choice - 1]]))
    return out


def cases(folder):
    c = json.loads((folder / "curve_inputs.json").read_text())["curves"]
    original = [v for v in c if v["curve"][0:2] == ["Nyman", "Nyman original"]]
    return [
        [v for v in original if v["curve"][-1] == d]
        for d in sorted({v["curve"][-1] for v in original})
    ]


def collect(folder):
    archive = json.loads((folder / "revised_inputs.json").read_text())
    reference = pd.read_csv(folder / "forecasts.csv.gz", usecols=GROUP)
    joined = reference.copy()
    cols = [f"phenopop/joint200_{k}" for k in KINDS]
    for name in cols:
        joined[name] = np.nan
    estimates = []
    for file in sorted(folder.glob("joint_fit_*.json")):
        v = json.loads(file.read_text())
        estimates.append(v)
        key = v["group"]
        drug = key[-1]
        for j, dose in enumerate(v["dose"]):
            if dose <= 0:
                continue
            mask = (
                joined.site.eq(key[0])
                & joined.cohort.eq(key[1])
                & joined.background.eq(key[2])
                & joined.plate.eq(key[3])
                & joined.line.eq(key[4])
                & joined.drug.eq(drug)
                & joined.dose.eq(dose)
            )
            if mask.sum() != 1 or np.isfinite(joined.loc[mask, cols].to_numpy()).any():
                raise ValueError("Physical drug/dose alignment")
            if "forecasts" in v:
                joined.loc[mask, cols] = [v["forecasts"][k][j] for k in KINDS]
    if len(estimates) != 9 or len({tuple(v["group"]) for v in estimates}) != 9:
        raise ValueError("Incomplete native replicate study")
    out = folder / "joint_original.csv.gz"
    joined.to_csv(out, index=False, compression={"method": "gzip", "mtime": 0})
    counts = {c: int(np.isfinite(joined[c]).sum()) for c in cols}
    report = {
        "input_sha256": archive["corrected_input_sha256"],
        "forecast_sha256": digest(out),
        "native_version": "pyPhenoPop 0.0.2 with original 200 starts and 3 measured biological runs",
        "eligible_positive_groups": 18,
        "biological_runs_per_curve": 3,
        "drug_dose_series": 9,
        "finite_by_method": counts,
        "unsupported_positive_groups": int(joined.dose.gt(0).sum() - 18),
        "converged": {
            str(n): sum(
                v.get("native", {}).get(str(n), {}).get("selected_converged", False)
                for v in estimates
            )
            for n in (1, 2)
        },
        "status_by_curve": {
            v["group"][-1]: v.get("status", "issued") for v in estimates
        },
    }
    (folder / "joint_original_coverage.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["fit", "collect"])
    cli.add_argument("folder", type=Path)
    cli.add_argument("--split", nargs=2, type=int, default=[0, 1])
    a = cli.parse_args()
    if a.step == "collect":
        collect(a.folder)
    else:
        import pyphenopop.mixpopid as upstream

        for i, c in enumerate(cases(a.folder)):
            if i % a.split[1] != a.split[0]:
                continue
            out = a.folder / f"joint_fit_{i}.json"
            if out.exists():
                continue
            try:
                r = fit(c, upstream)
            except (ValueError, RuntimeError, IndexError, FloatingPointError) as err:
                d, runs, x = inputs(c)
                r = {
                    "group": [*c[0]["curve"][:-2], c[0]["curve"][-1]],
                    "runs": runs,
                    "dose": d.tolist(),
                    "status": str(err),
                    "native": {},
                }
            partial = out.with_suffix(".tmp")
            partial.write_text(json.dumps(r, allow_nan=False) + "\n")
            partial.replace(out)
