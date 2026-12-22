"""Issue the published PhenoPop model separately for every repeated physical dose curve."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
from repeat_sparse_growth_phenopop import native

CONTEXT = ["site", "cohort", "background", "plate", "line", "acquisition"]
GROUP = ["site", "plate", "line", "drug", "dose", "cohort", "background"]
NATIVE = ("one", "two", "bic")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def physical_curves(raw):
    if raw.duplicated([*CONTEXT, "well"]).any() or not set(raw.arm).issubset(
        {"control", "single"}
    ):
        raise ValueError("Mixed assay arms or repeated physical measurements")
    if (
        not np.isfinite(raw[["dose", "count24", "count48"]]).all().all()
        or (raw[["dose", "count24", "count48"]] < 0).any().any()
    ):
        raise ValueError("Invalid early concentration or count")
    for identity, rows in raw.groupby(CONTEXT, sort=True):
        vehicle = rows[rows.arm.eq("control")]
        if vehicle.empty or vehicle.dose.ne(0).any() or vehicle.drug.nunique() != 1:
            raise ValueError("Missing or ambiguous background vehicle")
        for drug, treated in rows[rows.arm.eq("single")].groupby("drug", sort=True):
            if treated.dose.le(0).any():
                raise ValueError("Expected strictly positive single-agent dose")
            rows_by_dose = (
                pd.concat([vehicle, treated])
                .groupby("dose", as_index=False)
                .agg(
                    count24=("count24", "mean"),
                    count48=("count48", "mean"),
                    wells=("well", "size"),
                )
            )
            yield {
                "curve": [*identity, drug],
                "control_drug": vehicle.drug.iloc[0],
                "control_wells": sorted(vehicle.well.astype(str)),
                **{
                    k: rows_by_dose[k].tolist()
                    for k in ("dose", "count24", "count48", "wells")
                },
            }


def count_mean(logs, prior, weight):
    values = np.asarray(logs, float)
    if not np.isfinite(values).all():
        return np.nan
    plus_one = np.asarray(prior) + 1
    return np.log2(
        np.average(plus_one * np.exp2(values), weights=weight)
        / np.average(plus_one, weights=weight)
    )


def fit(curve, budget, engine):
    d, a, b = (np.asarray(curve[k]) for k in ("dose", "count24", "count48"))
    seed = int.from_bytes(
        hashlib.sha256(json.dumps(curve["curve"]).encode()).digest()[:4], "big"
    )
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        try:
            values, receipt = native(d, a, b, seed, engine, budget)
        except (ValueError, RuntimeError, IndexError, FloatingPointError) as error:
            values = [None] * 3
            receipt = {"status": type(error).__name__ + ": " + str(error)}
        forecast = {
            name: (
                np.log2((p + 1) / (b + 1)).tolist()
                if p is not None
                else [None] * len(b)
            )
            for name, p in zip(NATIVE, values)
        }
    return {
        "curve": curve["curve"],
        "seed": seed,
        "budget": budget,
        "native": receipt,
        "forecasts": forecast,
        "host": platform.node(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def assemble(folder):
    manifest = json.loads((folder / "curve_inputs.json").read_text())
    curves = manifest["curves"]
    records = {}
    for path in sorted(folder.glob("fitted_*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            key = (r["budget"], tuple(r["curve"]))
            if key in records:
                raise ValueError("Duplicate fitted curve")
            records[key] = r
    if set(records) != {(n, tuple(c["curve"])) for n in (8, 200) for c in curves}:
        raise ValueError("Incomplete native optimization")
    columns = [f"phenopop/native{n}_{kind}" for n in (8, 200) for kind in NATIVE]
    all_rows = []
    for c in curves:
        base = dict(zip(CONTEXT, c["curve"][:-1]))
        for i, dose in enumerate(c["dose"]):
            row = dict(
                **base,
                drug=c["curve"][-1] if dose > 0 else c["control_drug"],
                dose=dose,
                count48=c["count48"][i],
                replicates=c["wells"][i],
            )
            for n in (8, 200):
                r = records[n, tuple(c["curve"])]
                for kind in NATIVE:
                    row[f"phenopop/native{n}_{kind}"] = r["forecasts"][kind][i]
            all_rows.append(row)
    donors = pd.DataFrame(all_rows)
    # A common vehicle belongs to every drug curve in its own acquisition. Use it once.
    donor_keys = [*GROUP, "acquisition"]
    aggregation = {
        **{k: "median" for k in columns},
        "count48": "first",
        "replicates": "first",
    }
    per_donor = donors.groupby(donor_keys, as_index=False).agg(aggregation)
    out = []
    for key, sub in per_donor.groupby(GROUP):
        row = dict(zip(GROUP, key), replicates=int(sub.replicates.sum()))
        for column in columns:
            row[column] = count_mean(sub[column], sub.count48, sub.replicates)
        out.append(row)
    forecasts = pd.DataFrame(out)
    for name, table in (("forecasts", forecasts), ("per_acquisition", per_donor)):
        table.to_csv(
            folder / (name + ".csv.gz"),
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
    coverage = {
        "input_sha256": manifest["input_sha256"],
        "curve_inputs_sha256": digest(folder / "curve_inputs.json"),
        "forecast_sha256": digest(folder / "forecasts.csv.gz"),
        "rows": len(forecasts),
        "curves": len(curves),
        "coverage": {},
        "native_optimizer": {},
    }
    for (site, cohort), block in forecasts[forecasts.dose.gt(0)].groupby(
        ["site", "cohort"]
    ):
        coverage["coverage"][site + "/" + cohort] = {
            "eligible": len(block),
            "finite": {c: int(np.isfinite(block[c]).sum()) for c in columns},
        }
    for n in (8, 200):
        rs = [r["native"] for (k, key), r in records.items() if k == n]
        coverage["native_optimizer"][str(n)] = {
            kind: sum(bool(r.get(kind, {}).get("selected_converged")) for r in rs)
            for kind in ["1", "2"]
        }
        coverage["native_optimizer"][str(n)]["bic_two"] = sum(
            r.get("bic_selected_components") == 2 for r in rs
        )
    (folder / "coverage.json").write_text(
        json.dumps(coverage, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["prepare", "fit", "collect"])
    cli.add_argument("folder", type=Path)
    cli.add_argument("--early", type=Path)
    cli.add_argument("--starts", type=int, choices=[8, 200])
    cli.add_argument("--split", nargs=2, type=int, default=[0, 1])
    cli.add_argument("--index", type=int)
    args = cli.parse_args()
    if args.step == "prepare":
        expected = "7c4bb3449b561e0dc625894575c2a8faea9adbb1b75322272d8d68782084c3b3"
        if digest(args.early) != expected:
            raise ValueError("Different early physical inputs")
        raw = pd.read_csv(
            args.early,
            usecols=[*CONTEXT, "well", "arm", "drug", "dose", "count24", "count48"],
            dtype={k: str for k in [*CONTEXT, "well", "arm", "drug"]},
        )
        curves = list(physical_curves(raw))
        (args.folder / "curve_inputs.json").write_text(
            json.dumps(
                {
                    "input_sha256": expected,
                    "physical_histories": len(raw),
                    "curves": curves,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
    elif args.step == "fit":
        import pyphenopop.mixpopid as upstream

        for i, c in enumerate(
            json.loads((args.folder / "curve_inputs.json").read_text())["curves"]
        ):
            if (args.index is None or i == args.index) and i % args.split[
                1
            ] == args.split[0]:
                print(
                    json.dumps(fit(c, args.starts, upstream), allow_nan=False),
                    flush=True,
                )
    else:
        assemble(args.folder)
