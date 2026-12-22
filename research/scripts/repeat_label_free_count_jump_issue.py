"""Issue equal-input competing JUMP nuclear counts while both laboratories' targets are concealed."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_label_free_count_foundation import inputs
from repeat_label_free_count_issue import digest, protected_json
from repeat_label_free_count_jump_benchmark import joined_features
from repeat_label_free_count_jump_models import estimators
from repeat_label_free_count_models import bank


def read_inputs(jump, site, native=None):
    original = jump / "source_roster.json"
    if (
        digest(original)
        != json.loads((jump / "registration.json").read_text())["source_roster_sha256"]
    ):
        raise ValueError("Physical roster changed")
    rows = []
    for r in json.loads(original.read_text()):
        if r["site"] != site:
            continue
        physical = jump / "physical" / r["id"]
        obs = json.loads((physical / "projected.json").read_text())
        if obs["native_sha256"] != json.loads(
            (physical / "masked_download.json").read_text()
        )["native_sha256"] or any(obs[k] != r[k] for k in ("id", "role", "group")):
            raise ValueError("Original field observation mismatch")
        features = obs["features"]
        if native is not None:
            v = json.loads((native / (r["id"] + ".json")).read_text())
            if v["id"] != r["id"] or v["image_sha256"] != obs["pixels_sha256"]:
                raise ValueError("Native instance reader used different image")
            features = dict(features, **v["features"])
        row = {
            "field": r["id"],
            "site": site,
            "group": r["group"],
            "role": r["role"],
            "features": features,
            "optical": json.loads((physical / "optical.json").read_text()),
            "pixel_sha256": obs["pixels_sha256"],
            "plate": r["plate"],
            "well": r["well"],
        }
        if r["role"] == "calibration":
            count = json.loads((physical / "calibration_source.json").read_text())[
                "count"
            ]
            audit = json.loads(
                (physical / "independent_object_recount.json").read_text()
            )
            if (
                obs["calibration_count"] != count
                or not audit["agrees"]
                or audit["native_unique_objects"] != count
            ):
                raise ValueError("Source measurement audit differs")
            row["count"] = count
        elif "calibration_count" in obs or "count" in obs:
            raise ValueError("Unexpected local label in held field")
        rows.append(row)
    cal = [r for r in rows if r["role"] == "calibration"]
    if (
        len(cal) != 24
        or len({r["group"] for r in cal}) != 4
        or len({r["field"] for r in rows}) != len(rows)
    ):
        raise ValueError("Physical local calibration budget differs")
    return rows


def write_forecasts(folder, ids, field):
    names = sorted(field)
    values = np.asarray([field[name] for name in names])
    if (
        len(ids) != len(set(ids))
        or not names
        or values.shape != (len(names), len(ids))
        or not np.isfinite(values).all()
        or np.any(values < 0)
    ):
        raise ValueError("Incomplete, unkeyed or nonphysical forecast")
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "forecasts.npz"
    if not file.exists():
        tmp = folder / "forecasts.pending.npz"
        np.savez_compressed(tmp, ids=ids, names=names, values=values)
        tmp.replace(file)
    with np.load(file, allow_pickle=False) as z:
        if (
            z["ids"].tolist() != ids
            or z["names"].tolist() != names
            or not np.array_equal(z["values"], values)
        ):
            raise ValueError("Competing sealed forecast")
    return file


def direct_fields(cal, hold):
    counts = [r["count"] for r in cal]
    groups = [r["group"] for r in cal]
    methods = {}
    for prefix, f in (
        ("original", lambda rs: [r["features"] for r in rs]),
        ("with_matches", joined_features),
    ):
        methods.update(
            {
                prefix + "/" + k: v
                for k, v in bank(f(cal), counts, f(hold), groups).items()
            }
        )
    methods.update(
        estimators(
            [r["optical"] for r in cal], counts, groups, [r["optical"] for r in hold]
        )
    )
    return methods


def published_fields(rows, folder, weights, specs, device):
    from repeat_tabicl_regression import tabicl_predict

    methods = {}
    for prefix, extended in [("original", False), ("with_matches", True)]:
        records = [
            dict(
                r,
                features=(
                    dict(r["features"], **r["optical"]) if extended else r["features"]
                ),
            )
            for r in rows
        ]
        for spec in specs:
            x, y, q, ids = inputs(records, spec)
            for target in ["log", "count"]:
                key = prefix + "/" + spec + "/" + target
                sub = folder / "components" / prefix / spec / target
                cache = sub / "forecasts.npz"
                if not cache.is_file():
                    z = tabicl_predict(
                        x,
                        np.log2(1 + y) if target == "log" else y,
                        q,
                        weights,
                        device,
                        n_estimators=8,
                        query_batch_size=64,
                    )
                    field = {
                        key + "/" + name: np.maximum(
                            0,
                            (np.exp2(np.clip(v, 0, 30)) - 1 if target == "log" else v),
                        )
                        for name, v in z.items()
                    }
                    write_forecasts(sub, ids, field)
                with np.load(cache, allow_pickle=False) as z:
                    if z["ids"].tolist() != ids:
                        raise ValueError("Changed published-model evaluation order")
                    methods.update(zip(z["names"].tolist(), z["values"], strict=True))
    return methods


def issue(jump, site, action, native, weights, device):
    rows = read_inputs(jump, site, native)
    tag = ("native_" if native else "hand_") + action
    folder = jump / "stages" / tag / str(site)
    folder.mkdir(parents=True, exist_ok=True)
    protected_json(folder / "inputs.json", rows)
    cal = [r for r in rows if r["role"] == "calibration"]
    held = [r for r in rows if r["role"] == "held"]
    if action == "direct":
        field = direct_fields(cal, held)
    else:
        if weights is None:
            raise ValueError("Published weights required")
        field = published_fields(
            rows,
            folder,
            weights,
            ["objects", "style_pca", "full"] if native else ["objects"],
            device,
        )
    ids = [r["field"] for r in held]
    forecast = write_forecasts(folder, ids, field)
    protected_json(
        folder / "receipt.json",
        {
            "site": site,
            "methods": len(field),
            "fields": len(ids),
            "forecast_sha256": digest(forecast),
            "inputs_sha256": digest(folder / "inputs.json"),
            "source_roster_sha256": digest(jump / "source_roster.json"),
            "registration_sha256": digest(jump / "optical_protocol.json"),
            "weights_sha256": digest(weights) if weights else None,
            "native": bool(native),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jump", type=Path)
    p.add_argument("site", type=int, choices=[5, 10])
    p.add_argument("action", choices=["direct", "foundation"])
    p.add_argument("--native", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    issue(a.jump, a.site, a.action, a.native, a.weights, a.device)
