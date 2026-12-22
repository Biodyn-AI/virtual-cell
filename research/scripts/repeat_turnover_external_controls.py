"""Issue equal-input genetic-complex and historical controls for a future 24-hour assay."""

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
from repeat_turnover_controls import (
    digest,
    donor_training,
    early_design,
    estimators,
    numeric_bank,
    tabicl,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DPT_HASH = "97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb"


def masks(frame):
    anchor = frame["anchor"].astype(bool)
    if np.isfinite(frame["y"][~anchor]).any():
        raise ValueError("A held 24-hour measurement appeared within training")
    if set(frame["group"][anchor]) & set(frame["group"][~anchor]):
        raise ValueError("A local calibration group was also held")
    return anchor & np.isfinite(frame["y"]), ~anchor


def encode_predictions(bank):
    mat = np.clip(np.column_stack(list(bank.values())), 0, 1)
    if not np.isfinite(mat).all():
        raise ValueError("Nonfinite predictions")
    return {"names": np.array(list(bank)), "values": mat}


def prepare(root, prior, site):
    d = np.load(root / "features" / f"{site}.npz")
    folder = prior if site in ("dalian", "munich") else root
    with (
        np.load(folder / f"{site}_blind.npz") as raw,
        np.load(prior / "neurons.npz") as historical,
    ):
        order = {k: i for i, k in enumerate(raw["ids"])}
        ix = np.array([order[k] for k in d["ids"]])
        p = {k: raw[k][ix] for k in ("ids", "gene", "group", "early", "early_rsd")}
        if not np.array_equal(p["group"], d["group"]):
            raise ValueError("Training group IDs differ")
        h = {k: historical[k] for k in historical}
        hx, hy, _ = donor_training(h)
        packet = {k: d[k] for k in ("ids", "anchor", "group", "X", "rich", "y")}
        packet.update(
            legacy=early_design(p, h), raw_early=p["early"], hist_x=hx, hist_y=hy
        )
    masks(packet)
    if not np.isfinite(packet["X"]).all() or not np.isfinite(packet["rich"]).all():
        raise ValueError("Incomplete shared feature set")
    return packet


def numeric(packet):
    fit, held = masks(packet)
    y = packet["y"]
    original = numeric_bank(
        packet["hist_x"],
        packet["hist_y"],
        packet["legacy"],
        {
            "early": packet["raw_early"],
            "anchor": packet["anchor"],
            "group": packet["group"],
        },
        y[:, None],
    )
    result = {"legacy/" + k: v for k, v in original.items()}
    for key in ("X", "rich"):
        x = packet[key]
        for target in ("direct", "residual"):
            base = packet["X"][:, 0] ** 4 if target == "residual" else np.zeros(len(x))
            # Direct estimator helper bounds fractions. Map signed residuals to [0,1] before fitting this helper.
            response = (y[fit] - base[fit] + 1) / 2 if target == "residual" else y[fit]
            estimates = estimators(x[fit], response, x[held])
            knn = make_pipeline(
                StandardScaler(),
                KNeighborsRegressor(
                    n_neighbors=min(31, int(fit.sum())), weights="distance"
                ),
            )
            estimates["knn"] = knn.fit(x[fit], response).predict(x[held])
            for name, v in estimates.items():
                result[f"{key}/{target}/{name}"] = np.clip(
                    2 * v - 1 + base[held] if target == "residual" else v, 0, 1
                )
    return result


def foundation(packet, kind, key, checkpoint):
    import torch

    torch.set_num_threads(2)
    fit, held = masks(packet)
    x = packet[key]
    y = packet["y"]
    result = {}
    if kind == "tabdpt":
        from tabdpt import TabDPTRegressor, distribution_mean, distribution_median

        if digest(checkpoint) != DPT_HASH:
            raise ValueError("Unknown TabDPT weights")
    for mode in ("direct", "residual"):
        # Preserve F10's median early phase as the reference for that budget subset.
        phase = packet["legacy"][:, 0] if key == "legacy" else packet["X"][:, 0]
        b = phase**4 if mode == "residual" else np.zeros(len(x))
        if kind == "tabicl":
            estimates = tabicl(
                x[fit],
                y[fit] - b[fit],
                x[held],
                packet["group"][fit],
                checkpoint,
                "cpu",
            )
        else:
            model = TabDPTRegressor(
                model_weight_path=str(checkpoint),
                device="cpu",
                context_reduction="subsample",
                use_flash=False,
                compile=False,
                verbose=False,
            )
            model.fit(x[fit], y[fit] - b[fit])
            distribution = model.predict(
                x[held],
                n_ensembles=8,
                context_size=min(1536, int(fit.sum())),
                # Queries attend only to calibration tokens. Larger groups reuse that context.
                batch_size=2048 if int(held.sum()) > 1536 else 128,
                seed=42,
                output_type="full",
            )
            estimates = {
                "mean": distribution_mean(distribution),
                "median": distribution_median(distribution),
            }
        for name, v in estimates.items():
            result[f"{key}/{mode}/{kind}_{name}"] = np.clip(
                np.asarray(v).reshape(-1) + b[held], 0, 1
            )
    return result


def save(packet, bank, stream):
    fit, held = masks(packet)
    np.savez_compressed(
        stream,
        ids=packet["ids"][held],
        anchors=packet["ids"][fit],
        **encode_predictions(bank),
    )


def merge(root, site, packet):
    f = root / "controls"
    parts = f / "parts"
    fit, held = masks(packet)
    bank = {}
    checks = {}
    for variant in [
        "numeric",
        "tabicl_X",
        "tabicl_rich",
        "tabicl_legacy",
        "tabdpt_X",
        "tabdpt_rich",
    ]:
        path = parts / f"{site}_{variant}.npz"
        checks[path.name] = digest(path)
        with np.load(path) as a:
            if not np.array_equal(a["ids"], packet["ids"][held]) or not np.array_equal(
                a["anchors"], packet["ids"][fit]
            ):
                raise ValueError("A competitor has different anchor/query rows")
            for j, name in enumerate(a["names"]):
                if name in bank:
                    raise ValueError("Duplicate method name")
                bank[name] = a["values"][:, j]
    bank["legacy/three_way"] = (
        bank["legacy/local_oof_blend"]
        + bank["legacy/direct/tabicl_median"]
        + bank["legacy/residual/tabicl_median"]
    ) / 3
    for features in ("X", "rich"):
        ids = [
            f"{features}/{mode}/{kind}_median"
            for mode in ("direct", "residual")
            for kind in ("tabicl", "tabdpt")
        ]
        bank[f"{features}/foundation_medians"] = np.mean([bank[n] for n in ids], 0)
    bank["all/fixed_median"] = np.median(np.column_stack(list(bank.values())), 1)
    with (f / f"{site}.partial").open("wb") as stream:
        save(packet, bank, stream)
    dest = f / f"{site}.npz"
    (f / f"{site}.partial").replace(dest)
    (f / f"{site}.json").write_text(
        json.dumps(
            {
                "forecast": digest(dest),
                "features": digest(root / "features" / f"{site}.npz"),
                "parts": checks,
                "methods": len(bank),
            },
            indent=2,
        )
        + "\n"
    )
    print(site, len(bank), held.sum(), fit.sum(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["packet", "numeric", "tabicl", "tabdpt", "merge"])
    p.add_argument("--root", type=Path)
    p.add_argument("--prior", type=Path)
    p.add_argument("--site")
    p.add_argument("--field", default="X", choices=["X", "legacy", "rich"])
    p.add_argument("--weights", type=Path)
    p.add_argument("--stream", action="store_true")
    a = p.parse_args()
    if a.stream:
        if a.stage != "numeric":
            raise ValueError("Only numerical baselines run in streamed mode")
        with np.load(io.BytesIO(sys.stdin.buffer.read())) as packet:
            output = io.BytesIO()
            save(packet, numeric(packet), output)
            sys.stdout.buffer.write(output.getvalue())
    else:
        folder = a.root / "controls/parts"
        folder.mkdir(parents=True, exist_ok=True)
        packet_path = folder / f"{a.site}_packet.npz"
        if a.stage == "packet":
            np.savez_compressed(packet_path, **prepare(a.root, a.prior, a.site))
        else:
            with np.load(packet_path) as packet:
                if a.stage == "merge":
                    merge(a.root, a.site, packet)
                else:
                    predictions = (
                        numeric(packet)
                        if a.stage == "numeric"
                        else foundation(packet, a.stage, a.field, a.weights)
                    )
                    suffix = (
                        a.stage if a.stage == "numeric" else a.stage + "_" + a.field
                    )
                    dest = folder / f"{a.site}_{suffix}.npz"
                    with dest.with_suffix(".partial").open("wb") as stream:
                        save(packet, predictions, stream)
                    dest.with_suffix(".partial").replace(dest)
