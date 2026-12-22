"""Fit original PhenoPop curves to five early measurements at vehicle and one observed dose."""

import argparse
import contextlib
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

CLOCKS = (0, 12, 24, 36, 48)


def eligible_curves(groups):
    if any("72" in name for name in groups):
        raise ValueError("Held 72-hour values are unavailable")
    if groups.group_id.duplicated().any():
        raise ValueError("Repeated physical group")
    curves = []
    fields = [f"count{h}" for h in CLOCKS]
    for _, p in groups.groupby(
        ["site", "plate", "line", "acquisition", "background"], dropna=False
    ):
        ctr = p[p.arm.eq("control")]
        if len(ctr) > 1:
            raise ValueError("Ambiguous physical control")
        if ctr.empty:
            continue
        vehicle = ctr.iloc[0]
        if vehicle.dose != 0:
            raise ValueError("Invalid vehicle dose")
        for _, q in p[p.arm.eq("single")].iterrows():
            counts = np.stack(
                [vehicle[fields].to_numpy(float), q[fields].to_numpy(float)], axis=1
            )
            if (
                np.isfinite(counts).all()
                and (counts >= 0).all()
                and (counts[0] > 0).all()
                and q.dose > 0
            ):
                curves.append(
                    {
                        "id": q.group_id,
                        "control": vehicle.group_id,
                        "site": q.site,
                        "drug": q.drug,
                        "state": q.state,
                        "doses": [0.0, float(q.dose)],
                        "counts": counts.tolist(),
                    }
                )
    return curves


def future_population(dose, initial, params, n, population):
    p = params[0] if n == 2 else 1.0
    start = n - 1
    v = p * population(params[start : start + 4], dose, [72])[:, 0]
    if n == 2:
        v += (1 - p) * population(params[start + 4 : start + 8], dose, [72])[:, 0]
    return np.asarray(initial) * v


def native(curve, engine, budget):
    counts = np.asarray(curve["counts"])
    dose = np.asarray(curve["doses"])
    gid = curve["id"]
    seed = int.from_bytes(hashlib.sha256(gid.encode()).digest()[:4], "big")
    options = {} if budget == 200 else {"num_optim": budget}
    with tempfile.NamedTemporaryFile(suffix=".csv") as stream:
        np.savetxt(stream.name, counts, delimiter=",")
        np.random.seed(seed)
        with (
            np.errstate(all="ignore"),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            fit = engine.mixture_id(2, stream.name, list(CLOCKS), dose, 1, **options)
    choices = []
    info = {}
    for n in (1, 2):
        output = fit[f"{n}_subpopulations"]
        params = output["final_parameters"]
        y = future_population(dose, counts[0], params, n, engine.pop_expo)
        good = (
            np.isfinite(output["final_fval"])
            and np.isfinite(y).all()
            and (y >= 0).all()
        )
        choices.append(y.tolist() if good else None)
        info[str(n)] = {
            "parameters": np.asarray(params).tolist()
            if np.isfinite(params).all()
            else None,
            "nll": float(output["final_fval"])
            if np.isfinite(output["final_fval"])
            else None,
            "bic": float(output["BIC"]) if np.isfinite(output["BIC"]) else None,
            "finite": bool(good),
        }
    chosen = int(fit["summary"]["estimated_num_populations"])
    return {
        "id": gid,
        "control": curve["control"],
        "seed": seed,
        "budget": budget,
        "native": info,
        "selected": chosen,
        "future": [*choices, choices[chosen - 1]],
    }


def worker(folder, start, step, budget):
    import pyphenopop.mixpopid as upstream

    curves = json.loads((folder / "curve_inputs.json").read_text())
    for i in range(start, len(curves), step):
        path = folder / f"fit_{budget}_{i:04d}.json"
        if path.is_file():
            continue
        try:
            report = native(curves[i], upstream, budget)
        except (
            ValueError,
            RuntimeError,
            IndexError,
            FloatingPointError,
            OverflowError,
        ) as error:
            report = {
                "id": curves[i]["id"],
                "control": curves[i]["control"],
                "budget": budget,
                "future": [None] * 3,
                "error": str(error),
            }
        tmp = path.with_suffix(f".{os.getpid()}.partial")
        tmp.write_text(json.dumps(report, allow_nan=False) + "\n")
        tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--budget", type=int, default=8)
    a = p.parse_args()
    if a.source:
        g = pd.read_csv(
            a.source / "target_groups.csv",
            keep_default_na=False,
            float_precision="round_trip",
        )
        curves = eligible_curves(g)
        (a.folder / "curve_inputs.json").write_text(
            json.dumps(curves, ensure_ascii=False, allow_nan=False) + "\n"
        )
        print(len(curves), "eligible vehicle/treated curves")
    else:
        worker(a.folder, a.start, a.step, a.budget)
