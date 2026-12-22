"""Adapt calibration-only OCR-Stats log phase fits to held basal-rate measurements."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from repeat_fibroblast_respiration_model import context_label
from repeat_fibroblast_respiration_data import sha


def calibration_table(frame, cal):
    known = frame[frame.role.eq("calibration")].merge(
        cal, on="well_id", validate="one_to_one"
    )
    bc = ["basal" + str(i) for i in range(3)]
    cc = ["cycle" + str(i) for i in range(3)]
    raw = known[bc + cc].to_numpy(float)
    eligible = np.isfinite(raw).all(1) & (raw > 0).all(1)
    known = known[eligible].copy()
    raw = raw[eligible]
    if not np.allclose(np.median(raw[:, 3:], axis=1), known.response.to_numpy()):
        raise ValueError(
            "Individual calibration cycles disagree with the registered endpoint"
        )
    # Use a unique sample on a physical plate. Several dates can share a culture label.
    known["group"] = (
        known.plate.astype(str)
        + "/"
        + known.donor.astype(str)
        + "/"
        + known.culture.astype(str)
    )
    known["context"] = known.condition.map(context_label)
    known["log_ratio"] = np.log(raw[:, 3:]).mean(1) - np.log(raw[:, :3]).mean(1)
    long = pd.DataFrame(
        {
            "plate_id": np.repeat(known.plate.to_numpy(), 6),
            "well": np.repeat(known.well.to_numpy(), 6),
            "cell_culture": np.repeat(known.group.to_numpy(), 6),
            "Fibroblast_id": np.repeat(known.donor.to_numpy(), 6),
            "time": np.tile(np.arange(1, 7), len(known)),
            "Interval": np.tile(["Int1"] * 3 + ["Int2"] * 3, len(known)),
            "OCR": raw.ravel(),
        }
    )
    return long, known


def replicate_reference(frame, outcome):
    # The next measured physical well, in a fixed position order, is an experimental
    # repeat reference. Its late value is available for scoring only.
    v = np.asarray(outcome, float)
    pred = np.full(len(v), np.nan)
    f = frame.reset_index(drop=True)
    for indices in f.groupby(
        ["plate", "donor", "culture"], sort=False
    ).indices.values():
        idx = indices[np.isfinite(v[indices])]
        idx = idx[np.argsort(f.well.to_numpy()[idx], kind="stable")]
        if len(idx) > 1:
            pred[idx] = v[np.roll(idx, -1)]
    return pred


def run(root, site, stage):
    folder = root / site
    f = pd.read_csv(folder / "early.csv", dtype=str, keep_default_na=False)
    for j in range(3):
        f["basal" + str(j)] = f["basal" + str(j)].astype(float)
    cal = pd.read_csv(folder / "calibration_cycles.csv", float_precision="round_trip")
    orig = pd.read_csv(folder / "calibration.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(cal[orig.columns], orig)
    long, known = calibration_table(f, cal)
    if stage == "prepare":
        long.to_csv(folder / "domain_calibration_long.csv", index=False)
        return
    fit = pd.read_csv(folder / "domain_native_fits.csv")
    ratios = known.groupby("group", sort=True).agg(
        {"log_ratio": "mean", "donor": "first", "context": "first"}
    )
    audit = {}
    q = f[f.role.eq("held")].reset_index(drop=True)
    raw = q[["basal0", "basal1", "basal2"]].to_numpy()
    geo = np.median(raw, axis=1)
    good = (raw > 0).all(1)
    geo[good] = np.exp(np.mean(np.log(raw[good]), axis=1))
    mean = np.median(raw, axis=1)
    ctx = q.condition.map(context_label)
    pred = {}
    for method in ("LR", "RR"):
        values = fit[fit.model.eq(method)].set_index("group").reindex(ratios.index)
        if values.log_ratio.isna().any():
            raise ValueError("Missing physical calibration sample")
        if method == "LR":
            np.testing.assert_allclose(
                values.log_ratio, ratios.log_ratio, atol=2e-8, rtol=2e-8
            )
        delta = values.log_ratio.to_numpy()
        global_offset = np.median(delta)
        global_mean = np.mean(delta)
        d = ratios.assign(shift=delta)
        for tag, group, keys in (
            ("donor", ["donor"], q.donor),
            ("condition", ["context"], ctx),
            (
                "donor_condition",
                ["donor", "context"],
                pd.MultiIndex.from_arrays([q.donor, ctx]),
            ),
        ):
            tab = (
                d.groupby(group, sort=True)["shift"]
                .agg(["median", "size"])
                .reindex(keys)
            )
            count = tab["size"].fillna(0).to_numpy()
            offset = tab["median"].fillna(global_offset).to_numpy()
            pred[method + "/" + tag] = geo * np.exp(
                (count * offset + 3 * global_offset) / (count + 3)
            )
        pred[method + "/global_median"] = geo * np.exp(global_offset)
        pred[method + "/global_mean"] = geo * np.exp(global_mean)
        pred[method + "/median_basal"] = mean * np.exp(global_offset)
        audit[method] = values.engine.value_counts().to_dict()
    # This fixed published prior was learned from the Munich source itself. Keep it
    # out of that site's equal-input field; it is independent at Columbia.
    if site != "Munich":
        pred["OCRbayes/published_prior_ratio"] = geo * np.exp(-0.28 - 0.75)
    for col in ("donor", "context"):
        tab = ratios.groupby(col).log_ratio.agg(["mean", "var", "size"])
        within = float(np.nan_to_num(tab["var"].median(), nan=0.0))
        between = max(
            0.0,
            float(np.nan_to_num(tab["mean"].var(), nan=0.0))
            - float(np.median(within / tab["size"])),
        )
        z = tab.reindex(q.donor if col == "donor" else ctx)
        count = z["size"].fillna(0).to_numpy()
        reliab = np.divide(
            count * between,
            count * between + within,
            out=np.zeros(len(q)),
            where=count * between + within > 0,
        )
        global_mean = float(ratios.log_ratio.mean())
        delta = reliab * (z["mean"].fillna(global_mean).to_numpy() - global_mean)
        pred["hierarchical_phase_ratio/" + col] = geo * np.exp(global_mean + delta)
    names = sorted(pred)
    bank = np.column_stack([pred[n] for n in names])
    if not np.isfinite(bank).all():
        raise ValueError("Nonfinite held-domain projection")
    with np.load(root / "models" / (site + "_features.npz")) as z:
        if not np.array_equal(q.well_id, z["ids"][z["test"]]):
            raise ValueError("Different query wells in the native comparator")
    np.savez_compressed(
        root / "models" / (site + "_domain.npz"),
        ids=q.well_id.to_numpy(str),
        names=np.array(names),
        values=bank,
    )
    (folder / "domain_fit_audit.json").write_text(
        json.dumps(
            {
                "log_scale_calibration_wells": len(known),
                "enrolled_calibration_wells": len(cal),
                "enrolled_queries": len(q),
                "signed_median_basal_fallback": int((~good).sum()),
                "native_groups_by_engine": audit,
                "raw_fit_sha256": sha(folder / "domain_native_fits.csv"),
                "calibration_cycles_sha256": sha(folder / "calibration_cycles.csv"),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("site", choices=("Munich", "Columbia"))
    p.add_argument("stage", choices=("prepare", "issue"))
    a = p.parse_args()
    run(a.root, a.site, a.stage)
