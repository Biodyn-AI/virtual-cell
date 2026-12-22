"""Issue calibrated original and independent-position detection probabilities from public models."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_mass_continuation_models import ENDPOINTS, prepare, probabilities, weights


def kumo_prediction(x, y, query, size, cache):
    import os

    os.environ["HF_HUB_CACHE"] = str(cache)
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import sdm
    from huggingface_hub import constants

    assert Path(constants.HF_HUB_CACHE).resolve() == cache.resolve()
    cols = [f"x{i}" for i in range(x.shape[1])]

    def table(frame, stype):
        return sdm.TableTensor.from_pandas(
            df=frame, stypes={str(k): stype for k in frame}, device="cpu"
        )

    train = table(pd.DataFrame(x, columns=cols), "numerical")
    queries = table(pd.DataFrame(query, columns=cols), "numerical")
    labels = table(
        pd.DataFrame({"target": np.where(y, "measured", "absent")}), "categorical"
    )
    model = sdm.models.KumoTabular(task="classification", size=size, device="cpu")
    pieces = []
    with torch.inference_mode():
        model.fit(x=train, y=labels, num_estimators=8)
        for start in range(0, len(query), 128):
            v = model.predict(queries[start : start + 128]).to_pandas()
            if set(v.columns) != {"measured", "absent"} or not np.allclose(
                v.sum(1), 1, atol=2e-5
            ):
                raise ValueError(f"Unexpected official Kumo probabilities: {v.columns}")
            pieces.append(v["measured"].to_numpy())
    model.clear()
    return np.concatenate(pieces)


def public_prediction(kind, x, y, q, checkpoint):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(42)
    if kind == "tabicl":
        from tabicl import TabICLClassifier

        model = TabICLClassifier(
            model_path=checkpoint,
            allow_auto_download=False,
            device="cpu",
            n_estimators=8,
            batch_size=1,
            use_fa3=False,
            offload_mode=False,
            random_state=42,
            n_jobs=1,
        )
        model.fit(x, y)
        out = model.predict_proba(q)[:, 1]
    elif kind == "tabdpt":
        from tabdpt import TabDPTClassifier

        model = TabDPTClassifier(
            model_weight_path=str(checkpoint),
            device="cpu",
            use_flash=False,
            compile=False,
            verbose=False,
        )
        model.fit(x, y)
        out = model.ensemble_predict_proba(
            q, n_ensembles=8, context_size=min(1536, len(x)), batch_size=128, seed=42
        )[:, 1]
    else:
        out = kumo_prediction(x, y, q, kind.removeprefix("kumo_"), checkpoint)
    return out


def tree_models():
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier

    return {
        "xgboost": XGBClassifier(
            n_estimators=170,
            max_depth=3,
            learning_rate=0.04,
            n_jobs=1,
            random_state=42,
            tree_method="hist",
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=170,
            num_leaves=15,
            min_child_samples=15,
            learning_rate=0.04,
            verbosity=-1,
            n_jobs=1,
            random_state=42,
        ),
        "catboost": CatBoostClassifier(
            iterations=170,
            depth=4,
            learning_rate=0.05,
            thread_count=1,
            verbose=False,
            random_seed=42,
            allow_writing_files=False,
        ),
    }


def issue(root, kind, checkpoint):
    if kind != "boosted":
        expected = {
            "tabicl": "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
            "tabdpt": "97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb",
        }
        actual = checkpoint
        if kind.startswith("kumo_"):
            record = json.loads(
                (root / "public/kumo/weights_manifest.json").read_text()
            )
            name = kind.removeprefix("kumo_") + "/classifier.pt"
            actual = (
                checkpoint
                / "models--nvidia--Kumo-Tabular/snapshots"
                / record["revision"]
                / name
            )
            expected[kind] = record["files"][name]["sha256"]
        with actual.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected[kind]:
                raise ValueError(
                    "Public classifier weights differ from their registered original"
                )
    early = pd.read_csv(root / "source/early.csv")
    cal = pd.read_csv(root / "source/calibration.csv")
    out = {}
    tmp = root / "public/partial"
    tmp.mkdir(exist_ok=True, parents=True)
    rosters = (
        (("at_eight", cal[cal.landmark == 8]),)
        if kind.startswith("kumo")
        else (("at_eight", cal[cal.landmark == 8]), ("all_landmarks", cal))
    )
    for support, learn in rosters:
        learn = learn.reset_index(drop=True)
        a, b, base, groups, reduced = prepare(learn, early)
        for rep, cols in (("full", list(a)), ("reduced", reduced)):
            if kind in ("kumo_medium", "kumo_large") and rep == "reduced":
                continue
            x = a[cols].to_numpy(dtype=np.float32)
            q = b[cols].to_numpy(dtype=np.float32)
            for k, endpoint in enumerate(ENDPOINTS):
                y = learn[endpoint].to_numpy(dtype=int)
                names = (
                    ("xgboost", "lightgbm", "catboost")
                    if kind == "boosted"
                    else (kind,)
                )
                for name in names:
                    key = "/".join([name, support, rep])
                    part = tmp / ("_".join([name, support, rep, endpoint]) + ".npy")
                    if part.is_file():
                        pred = np.load(part)
                    else:
                        if kind == "boosted":
                            pred = probabilities(
                                tree_models()[name], x, y, weights(learn), q
                            )
                        else:
                            pred = public_prediction(kind, x, y, q, checkpoint)
                        if (
                            np.shape(pred) != (len(q),)
                            or not np.isfinite(pred).all()
                            or np.any((pred < 0) | (pred > 1))
                        ):
                            raise ValueError("Invalid public-classifier probability")
                        with part.with_suffix(".partial").open("wb") as f:
                            np.save(f, pred)
                        part.with_suffix(".partial").replace(part)
                        print(key, endpoint, len(pred), flush=True)
                    if key not in out:
                        out[key] = np.zeros((len(q), 2))
                    out[key][:, k] = pred
                    gc.collect()
    target = root / "parts" / (kind + ".npz")
    pending = target.with_suffix(".part")
    with pending.open("wb") as f:
        np.savez_compressed(
            f,
            ids=early.id.to_numpy(dtype=str),
            names=list(out),
            targets=ENDPOINTS,
            probs=np.stack(list(out.values())),
        )
    pending.replace(target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument(
        "kind",
        choices=(
            "boosted",
            "tabicl",
            "tabdpt",
            "kumo_small",
            "kumo_medium",
            "kumo_large",
        ),
    )
    cli.add_argument("--checkpoint", type=Path)
    issue(**vars(cli.parse_args()))
