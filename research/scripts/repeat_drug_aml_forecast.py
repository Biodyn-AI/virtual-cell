"""Generate and freeze all 74 equal-input AML assay forecasts before joining any held response."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
from repeat_drug_data import digest, write_json
from repeat_drug_dose_review import seal as add_original_controls
from repeat_drug_dose_robust import predict
from repeat_drug_tabicl_boosting import fit_one
from repeat_drug_tabicl_score import HALF, NOMINATED


def run(folder, stage, prior=None, weights=None):
    seal = json.loads((folder / "input_seal.json").read_text())
    for name in ("native", "inputs"):
        if digest(folder / (name + ".npz")) != seal[name]:
            raise ValueError("Masked assay packet changed")
    with np.load(folder / "native.npz") as z:
        native = dict(z)
    with np.load(folder / "inputs.npz") as z:
        packet = dict(z)
    q = np.flatnonzero(~native["training"])
    if stage == "classical":
        # Query batches keep the physical-state grids bounded. All calibration donors remain present.
        for i, chunk in enumerate(np.array_split(q, 6)):
            target = folder / f"classical_{i}.npz"
            if target.exists():
                continue
            idx = np.r_[np.flatnonzero(native["training"]), chunk]
            selected = {k: v[idx] for k, v in native.items()}
            shard = folder / "classical_parts" / str(i)
            code = shard / "frozen_code"
            code.mkdir(parents=True, exist_ok=True)
            # The historical pipeline fits 45 native methods, then its unchanged
            # auditor supplies 4PL, isotonic and historical-drug comparators.
            if not (shard / "forecasts.npz").exists():
                np.savez_compressed(shard / "inputs.npz", **selected)
                np.savez_compressed(shard / "forecasts.npz", **predict(selected))
            for name, source in [
                ("frozen_plan.md", folder / "frozen_plan.md"),
                ("cohort.json", folder / "metadata_summary.json"),
                (
                    "frozen_code/repeat_drug_dose.py",
                    Path(__file__).with_name("repeat_drug_dose.py"),
                ),
            ]:
                if not (shard / name).exists():
                    (shard / name).write_bytes(source.read_bytes())
            write_json(
                shard / "truth_roster.json",
                [
                    {"site": s, "family": f, "drug": d}
                    for s, f, d in zip(
                        native["site"][chunk],
                        native["family"][chunk],
                        native["drug"][chunk],
                    )
                ],
            )
            add_original_controls(shard)
            with np.load(shard / "forecasts.npz") as saved:
                arrays = dict(saved)
            if len(arrays["names"]) != 48 or not all(
                np.array_equal(arrays[tag], native[k][chunk])
                for tag, k in [
                    ("sites", "site"),
                    ("families", "family"),
                    ("drugs", "drug"),
                ]
            ):
                raise ValueError("Classical forecast roster mismatch")
            np.savez_compressed(target, **arrays)
            print("classical", i + 1, flush=True)
    elif stage == "trees":
        fam = native["family"][native["training"]]
        valid = np.array(
            [
                int.from_bytes(
                    hashlib.sha256(("drug-boost-v1/" + f).encode()).digest()[:8], "big"
                )
                % 5
                == 0
                for f in fam
            ]
        )
        preds = {}
        iterations = {}
        for engine in ("xgboost", "lightgbm", "catboost"):
            for p in ("direct", "linear", "hill"):
                train = 0 if p == "direct" else packet["train_" + p]
                prior_test = 0 if p == "direct" else packet["test_" + p]
                for objective in ("mae", "mse"):
                    key = f"{engine}_{p}_{objective}"
                    raw, iterations[key] = fit_one(
                        engine,
                        objective,
                        packet["train_X"],
                        packet["train_y"] - train,
                        fam,
                        valid,
                        packet["test_X"],
                    )
                    preds[key] = raw + prior_test
            print(engine, flush=True)
        preds["three_engine_residual_mean"] = np.mean(
            [v for k, v in preds.items() if k.endswith(("linear_mae", "hill_mae"))],
            axis=0,
        )
        np.savez_compressed(
            folder / "trees.npz",
            names=list(preds),
            values=np.stack(list(preds.values())),
        )
        write_json(folder / "tree_iterations.json", iterations)
    elif stage == "foundation":
        from tabicl import TabICLRegressor

        if (
            prior not in ("direct", "linear", "hill")
            or digest(Path(weights))
            != "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"
        ):
            raise ValueError("Unknown frozen model or weights")
        train = 0 if prior == "direct" else packet["train_" + prior]
        test = 0 if prior == "direct" else packet["test_" + prior]
        # Exactly eight official ensemble members. A single physical ensemble batch and
        # cached 512-row query chunks reduce peak memory without changing training data.
        model = TabICLRegressor(
            model_path=str(weights),
            allow_auto_download=False,
            device="cpu",
            n_estimators=8,
            batch_size=1,
            kv_cache=True,
            n_jobs=1,
            use_fa3=False,
            offload_mode=False,
            random_state=42,
        )
        model.fit(packet["train_X"], packet["train_y"] - train)
        draws = []
        for start in range(0, len(q), 512):
            value = model.predict(
                packet["test_X"][start : start + 512], output_type=["mean", "median"]
            )
            draws.append(np.stack([value[k] for k in ("mean", "median")]))
            if start % (512 * 10) == 0:
                print(prior, start, len(q), flush=True)
        temporary = folder / ("foundation_" + prior + ".pending.npz")
        np.savez_compressed(
            temporary,
            names=[f"tabicl_{prior}_mean", f"tabicl_{prior}_median"],
            values=np.concatenate(draws, axis=1) + test,
        )
        temporary.replace(folder / ("foundation_" + prior + ".npz"))
    elif stage == "freeze":
        rows = []
        rosters = {}
        for p in sorted(folder.glob("classical_*.npz")):
            with np.load(p) as z:
                rows.append(z["values"])
                names = z["names"].tolist()
            rosters[p.name] = digest(p)
        if len(rows) != 6:
            raise ValueError("Incomplete classical predictions")
        values = np.concatenate(rows, axis=1)
        for k in (
            "foundation_direct.npz",
            "foundation_linear.npz",
            "foundation_hill.npz",
            "trees.npz",
        ):
            p = folder / k
            with np.load(p) as z:
                names.extend(z["names"].tolist())
                values = np.r_[values, z["values"]]
            rosters[k] = digest(p)
        values = np.r_[
            values,
            (
                (values[names.index("robust_stack")] + values[names.index(NOMINATED)])
                / 2
            )[None, :],
        ]
        names.append(HALF)
        if (
            len(set(names)) != 74
            or values.shape != (74, len(q))
            or not np.isfinite(values).all()
        ):
            raise ValueError("Incomplete numeric panel")
        np.savez_compressed(
            folder / "forecasts.npz",
            names=names,
            values=values,
            site=native["site"][q],
            family=native["family"][q],
            drug=native["drug"][q],
            registry_index=native["registry_index"][q],
        )
        write_json(
            folder / "forecast_seal.json",
            {
                "inputs": seal,
                "components": rosters,
                "forecasts": digest(folder / "forecasts.npz"),
            },
        )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("folder", type=Path)
    arg.add_argument("stage", choices=["classical", "trees", "foundation", "freeze"])
    arg.add_argument("--prior")
    arg.add_argument("--weights", type=Path)
    opt = arg.parse_args()
    if opt.stage == "foundation":
        if opt.prior not in ("direct", "linear", "hill"):
            arg.error("Choose one of direct, linear or hill")
        with (opt.folder / ("foundation_" + opt.prior + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            saved = opt.folder / ("foundation_" + opt.prior + ".npz")
            if saved.exists():
                with np.load(saved) as z, np.load(opt.folder / "inputs.npz") as packet:
                    if (
                        z["values"].shape != (2, len(packet["test_X"]))
                        or not np.isfinite(z["values"]).all()
                    ):
                        raise ValueError("Incomplete saved foundation predictions")
            else:
                run(opt.folder, opt.stage, opt.prior, opt.weights)
    else:
        run(opt.folder, opt.stage, opt.prior, opt.weights)
