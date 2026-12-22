"""Learn an out-of-date physiological residual and test transfer to the held FCCP phase."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_dry_mass_score import immutable
from repeat_fibroblast_respiration_data import sha, verify_joint
from repeat_fibroblast_respiration_fit import balanced_subset, history_features
from repeat_fibroblast_respiration_model import SITES, well_weights
from repeat_fibroblast_respiration_score import comparison, inputs
from repeat_fibroblast_respiration_domain import replicate_reference
from repeat_respiratory_capacity_model import capacity_physics
from repeat_turnover_sparse_predict import public

PUBLIC = ("kumo_small", "kumo_medium", "tabicl")
NOMINEE = "virtual_cell/median_capacity_residual"
ALPHA = 0.05 / (38 * 39)


def combined(cols, physiology):
    bank = dict(cols)
    for name in ("two_phase", "basal_only", "ratio", "direct"):
        fields = np.column_stack([cols[a + "/" + name] for a in PUBLIC])
        bank["pooled/" + name + "/mean"] = fields.mean(1)
        median = np.median(fields, axis=1)
        # This median is the one designated model; aliases of it would create a spurious rival.
        bank[NOMINEE if name == "two_phase" else "pooled/" + name + "/median"] = median
    bank["physiology/alone"] = physiology
    return bank


def features(out, primary, site):
    f = inputs(primary, site)
    feature = primary / "models" / (site + "_features.npz")
    with np.load(feature) as z:
        if not np.array_equal(f.well_id, z["ids"]):
            raise ValueError("Physical roster differs")
        tr = np.flatnonzero(z["train"])
        q = np.flatnonzero(z["test"])
        y = z["y"]
        ex = pd.DataFrame(z["early"], columns=z["names"])
        full = z["no_identity"]
        groups = z["unit"]
    if np.isfinite(y[q]).any() or set(f.date.iloc[tr]) & set(f.date.iloc[q]):
        raise ValueError("Invalid physical dates")
    physfile = primary / "models" / (site + "_physiology.npz")
    with np.load(physfile) as z:
        if not np.array_equal(f.well_id.iloc[tr], z["train_ids"]) or not np.array_equal(
            f.well_id.iloc[q], z["ids"]
        ):
            raise ValueError("Original capacity model roster differs")
        p0 = z["oof"][:, z["oof_names"].tolist().index("two_phase")]
        p1 = z["values"][:, z["names"].tolist().index("two_phase")]
        b1 = z["values"][:, z["names"].tolist().index("basal_only")]
    b0 = np.full(len(tr), np.nan)
    for days in np.array_split(sorted(set(f.date.iloc[tr])), 4):
        held = f.date.iloc[tr].isin(days).to_numpy()
        original = capacity_physics(f, ex, y, tr[~held], tr[held])
        np.testing.assert_allclose(
            original["two_phase"], p0[held], rtol=1e-10, atol=1e-9
        )
        b0[held] = original["basal_only"]
    h, k = history_features(f, groups, ex.center.to_numpy(), y, tr, q)
    ratio0 = h[:, 1] * ex.basal.to_numpy()[tr]
    ratio1 = k[:, 1] * ex.basal.to_numpy()[q]
    old = np.column_stack([p0, b0, ratio0])
    fresh = np.column_stack([p1, b1, ratio1])
    # Using all three anchors as ordinary columns for every model gives the direct rival the
    # identical engineered information. Residualizing changes the fitted target alone.
    x = np.c_[full[tr], h[:, :4], old]
    future = np.c_[full[q], k[:, :4], fresh]
    keep = balanced_subset(f, tr, 1536)
    if not np.isfinite(x).all() or not np.isfinite(future).all():
        raise ValueError("Missing regression feature")
    np.savez_compressed(
        out / (site + "_features.npz"),
        ids=f.well_id.to_numpy(str)[q],
        train_ids=f.well_id.to_numpy(str)[tr[keep]],
        x=x[keep],
        future=future,
        anchors=old[keep],
        query_anchors=fresh,
        y=y[tr[keep]],
    )
    immutable(
        out / (site + "_source.json"),
        dict(
            source_registry_sha256=sha(primary / site / "source_registry.json"),
            capacity_features_sha256=sha(feature),
            physiology_sha256=sha(physfile),
            dates=sorted(set(f.date.iloc[tr])),
            held_wells=len(q),
        ),
    )


def fit(out, site, task, weight):
    if task not in PUBLIC:
        raise ValueError("Unknown frozen model")
    with np.load(out / (site + "_features.npz")) as z:
        x = z["x"]
        y = z["y"]
        q = z["future"]
        old = z["anchors"]
        new = z["query_anchors"]
        ids = z["ids"]
    cols = {}
    for i, style in enumerate(("two_phase", "basal_only", "ratio", "direct")):
        target = y - old[:, i] if style != "direct" else y
        anchor = new[:, i] if style != "direct" else 0
        pred = public(x, target, q, task, weight)
        cols[style] = pred["median"] + anchor
    names = list(cols)
    values = np.column_stack([cols[k] for k in names])
    if not np.isfinite(values).all():
        raise ValueError("Incomplete public predictions")
    np.savez_compressed(
        out / (site + "_" + task + ".npz"),
        ids=ids,
        names=np.array(names),
        values=values,
    )


def issue(out, primary):
    early = not (primary / "joint_seal.json").exists() and not any(
        (primary / site / "held.csv").exists() for site in SITES
    )
    banks = {}
    dependencies = [out / "registered_plan.md", out / "repro/run.py"]
    for s in SITES:
        p = out / (s + "_features.npz")
        dependencies.extend([p, out / (s + "_source.json")])
        with np.load(p) as z:
            ids = z["ids"]
            physiology = z["query_anchors"][:, 0]
        cols = {}
        for task in PUBLIC:
            part = out / (s + "_" + task + ".npz")
            dependencies.append(part)
            with np.load(part) as z:
                if not np.array_equal(z["ids"], ids):
                    raise ValueError("Different receiving wells")
                cols.update(
                    {
                        task + "/" + n: v
                        for n, v in zip(z["names"], z["values"].T, strict=True)
                    }
                )
        bank = combined(cols, physiology)
        names = sorted(bank)
        p = out / (s + "_issued.npz")
        np.savez_compressed(
            p,
            ids=ids,
            names=np.array(names),
            values=np.column_stack([bank[n] for n in names]),
        )
        banks[s] = sha(p)
    from repeat_dry_mass_provenance import snapshot

    dependencies.extend(
        snapshot(out, Path(__file__).parent, ["repeat_capacity_residual.py"])
    )
    # The prospective status is checked again after both numerical fields are completely written.
    prospective = (
        early
        and not (primary / "joint_seal.json").exists()
        and not any((primary / s / "held.csv").exists() for s in SITES)
    )
    immutable(
        out / "numeric_receipt.json",
        dict(
            family=38,
            prospective=prospective,
            alpha=ALPHA,
            banks=banks,
            nominee=NOMINEE,
            dependencies={str(p.relative_to(out)): sha(p) for p in dependencies},
        ),
    )


def score(out, primary):
    joint = verify_joint(primary)
    rec = json.loads((out / "numeric_receipt.json").read_text())
    original = json.loads((primary / "joint_seal.json").read_text())
    result = {}
    for si, s in enumerate(SITES):
        path = out / (s + "_issued.npz")
        held = primary / s / "held.csv"
        stamp = json.loads((primary / s / "truth.json").read_text())
        if (
            rec["banks"][s] != sha(path)
            or stamp["joint_sha256"] != joint
            or stamp["held_sha256"] != sha(held)
        ):
            raise ValueError("Changed evidence")
        frame = inputs(primary, s)
        frame = frame[frame.role.eq("held")].reset_index(drop=True)
        measured = pd.read_csv(held, float_precision="round_trip").set_index("well_id")
        if measured.index.duplicated().any() or set(frame.well_id) != set(
            measured.index
        ):
            raise ValueError("Changed outcome roster")
        y = measured.response.reindex(frame.well_id).to_numpy()
        ok = np.isfinite(y)
        with (
            np.load(path) as a,
            np.load(primary / original["forecast_banks_sha256"][s][0]) as b,
        ):
            if not np.array_equal(a["ids"], b["ids"]) or not np.array_equal(
                frame.well_id, a["ids"]
            ):
                raise ValueError("Physical order differs")
            names = b["names"].tolist() + [
                "residual_transfer/" + k if k != NOMINEE else k for k in a["names"]
            ]
            v = np.column_stack([b["values"], a["values"]])
        point, _, _ = comparison(
            frame[ok], y[ok], v[ok], names, NOMINEE, 38901 + si, draws=6000, alpha=ALPHA
        )
        if point["point_margin"] > 0:
            point, _, _ = comparison(
                frame[ok],
                y[ok],
                v[ok],
                names,
                NOMINEE,
                38901 + si,
                draws=100000,
                alpha=ALPHA,
            )
        point["identical_fields"] = [
            n
            for i, n in enumerate(names)
            if n != NOMINEE
            and np.allclose(v[:, i], v[:, names.index(NOMINEE)], rtol=0, atol=1e-12)
        ]
        reference = replicate_reference(frame, y)
        equiv = ok & np.isfinite(reference)
        point["replicate_reference_mae"] = (
            float(well_weights(frame[equiv]) @ abs(reference[equiv] - y[equiv]))
            if equiv.any()
            else None
        )
        result[s] = point
    immutable(
        out / "scores.json",
        dict(
            original_joint=joint,
            prospective=rec["prospective"],
            receipt_sha256=sha(out / "numeric_receipt.json"),
            sites=result,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("primary", type=Path)
    p.add_argument("stage", choices=("features", "fit", "seal", "score"))
    p.add_argument("--site", choices=SITES)
    p.add_argument("--model", choices=PUBLIC)
    p.add_argument("--weight", type=Path)
    a = p.parse_args()
    if a.stage == "features":
        features(a.root, a.primary, a.site)
    elif a.stage == "fit":
        fit(a.root, a.site, a.model, a.weight)
    elif a.stage == "seal":
        issue(a.root, a.primary)
    else:
        score(a.root, a.primary)
