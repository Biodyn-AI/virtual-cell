"""Estimate early drug growth using independent physical repeats and matched vehicle growth."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_matrix_analog_score import save_immutable
from repeat_sparse_growth_seal import KEYS, weighted_mae


def reliability(signal, noise):
    v = np.square(signal)
    return float(v / (v + noise**2)) if v + noise**2 > 0 else 0.0


def log_rate(a, b):
    return np.log2((b + 1) / (a + 1))


def issue(early):
    if any("72" in k for k in early):
        raise ValueError("72-hour fields are disallowed for inference")
    unit = ["site", "line", "background", "acquisition"]
    keys = list(KEYS)
    if early.duplicated([*unit, "plate", "well"]).any():
        raise ValueError("Each well must have a unique source measurement")
    if (
        not np.isfinite(early[["count24", "count48"]]).all().all()
        or (early[["count24", "count48"]] < 0).any().any()
    ):
        raise ValueError("Nuclear counts must be finite and nonnegative")
    if early[unit + ["plate", "well", "drug"]].isna().any().any():
        raise ValueError("Missing physical identity")
    f = early.copy()
    f["well_rate"] = log_rate(f.count24, f.count48)
    # Estimate matched untreated growth within the very same treatment background and acquisition.
    controls = (
        f[f.dose.eq(0)].groupby(unit, as_index=False)[["count24", "count48"]].mean()
    )
    controls["control_rate"] = log_rate(controls.count24, controls.count48)
    obs = f.groupby([*keys, "background", "acquisition"], as_index=False)[
        ["count24", "count48"]
    ].mean()
    tech_keys = [*keys, "background", "acquisition"]
    technical = f.groupby(tech_keys, as_index=False).agg(
        technical_wells=("well", "size"),
        technical_sd=("well_rate", "std"),
        technical_loss_fraction=("well_rate", lambda rates: (rates < 0).mean()),
    )
    obs = obs.merge(technical, on=tech_keys, validate="one_to_one")
    obs = obs.merge(
        controls[unit + ["control_rate"]], on=unit, how="left", validate="many_to_one"
    )
    obs["rate"] = log_rate(obs.count24, obs.count48)
    rows = []
    for _, peers in obs.groupby(
        ["site", "line", "background", "drug", "dose"], sort=False
    ):
        for plate, target in peers.groupby("plate", sort=False):
            other = peers[~peers.acquisition.isin(target.acquisition)]
            material = other if len(other) else peers
            rate = log_rate(target.count24.mean(), target.count48.mean())
            # Equal physical acquisitions prevent a plate with more technical wells from dominating.
            pooled = peers.groupby("acquisition")[["rate", "control_rate"]].mean()
            peer = float(material.rate.median())
            controls_available = pooled.control_rate.notna().all()
            control = (
                float(pooled.control_rate.median()) if controls_available else rate
            )
            current_control = (
                float(target.control_rate.median()) if controls_available else control
            )
            inhibition = (
                float((material.control_rate - material.rate).median())
                if controls_available
                else 0.0
            )
            n = len(pooled)
            noise = float(pooled.rate.std(ddof=1)) if n > 1 else 0.0
            ref_noise = (
                float(pooled.control_rate.std(ddof=1))
                if n > 1 and controls_available
                else 0.0
            )
            # When a published point averages multiple biological runs, its sampling variance is smaller.
            own_error = noise / np.sqrt(len(target.acquisition.unique()))
            uncertainty = ref_noise / np.sqrt(n)
            center = 0.5 * (rate + peer)
            corrected = current_control - inhibition if controls_available else peer
            gate = (
                reliability(max(0.0, control), np.hypot(0.25, uncertainty))
                if controls_available
                else 1.0
            )
            repeat_gate = reliability(rate - peer, own_error) if n > 1 else 1.0
            shrunken = peer + repeat_gate * (rate - peer)
            # Early loss across repeated preparations and a growing control are evidence for continuing cell loss.
            concordance = float((pooled.rate < 0).mean()) if n > 1 else 0.0
            accelerating = center + min(center, 0) * concordance
            out = target.iloc[0][keys].to_dict()
            out.update(
                rate=rate,
                control=control,
                repeat_runs=n,
                technical_wells=int(target.technical_wells.sum()),
                technical_sd=float(target.technical_sd.fillna(0).median()),
                technical_loss_fraction=float(target.technical_loss_fraction.mean()),
                physical_loss_fraction=concordance,
                background=target.background.iloc[0],
                has_vehicle=bool(controls_available),
                peer_rate=peer,
                peer_vehicle_adjusted=corrected,
                peer_blend=center,
                empirical_shrink=shrunken,
                vehicle_gate=gate,
                repeat_sd=noise,
                vehicle_sem=uncertainty,
                gate_rate=gate * rate,
                gate_peer=gate * center,
                gate_reliability=gate * shrunken,
                gate_accelerated=gate * accelerating,
                gate_vehicle_adjusted=gate * (rate + corrected) / 2,
                additive=log_rate(
                    target.count48.mean(),
                    max(0.0, 2 * target.count48.mean() - target.count24.mean()),
                ),
            )
            rows.append(out)
    return pd.DataFrame(rows)


def load_early(path):
    frame = pd.read_csv(
        path,
        float_precision="round_trip",
        dtype={k: str for k in (*KEYS[:-1], "acquisition", "well")},
    )
    if "background" not in frame:
        # Keep distinct heat/calcitriol treatments separate when those source labels are supplied.
        labels = [k for k in ("temperature_c", "calcitriol_nM") if k in frame]
        frame["background"] = (
            frame[labels].fillna("unspecified").astype(str).agg("|".join, axis=1)
            if labels
            else "standard"
        )
    return frame


def study(root, source, out):
    frame = issue(load_early(source / "early_nuclear_counts.csv"))
    positive = frame.dose.gt(0)
    frame = frame.loc[positive].copy()
    methods = [
        "rate",
        "peer_rate",
        "peer_vehicle_adjusted",
        "peer_blend",
        "empirical_shrink",
        "additive",
        "gate_rate",
        "gate_peer",
        "gate_reliability",
        "gate_accelerated",
        "gate_vehicle_adjusted",
    ]
    # Preserve the frozen approaches as equal-input anchors before adding any empirical corrections.
    with np.load(root / "forecasts.npz") as z:
        benchmarks = pd.DataFrame({k: z[k] for k in KEYS})
        for name in (
            "kinetics_and_direct_ridge",
            "native_and_tabicl",
            "chronos3/grouped/log",
            "previous_rate",
            "persistence",
        ):
            pred = z["values"][z["names"].tolist().index(name)]
            benchmarks[name] = pred
            methods.append(name)
        frame = frame.merge(benchmarks, on=list(KEYS), validate="one_to_one")
    for origin in ("kinetics_and_direct_ridge", "native_and_tabicl"):
        for new, val in [
            ("vehicle_gate", frame.vehicle_gate * frame[origin]),
            ("peer_adjusted", frame[origin] + 0.5 * (frame.peer_rate - frame.rate)),
            (
                "gate_peer_adjusted",
                frame.vehicle_gate
                * (frame[origin] + 0.5 * (frame.peer_rate - frame.rate)),
            ),
            (
                "gate_early_decline",
                frame.vehicle_gate
                * (frame[origin] + np.minimum(frame.peer_blend, 0.0)),
            ),
        ]:
            label = origin + "/" + new
            methods.append(label)
            frame[label] = val
    out.mkdir(exist_ok=True, parents=True)
    frame.to_csv(out / "early_only_forecasts.csv.gz", index=False)
    late = pd.read_csv(
        source / "late_nuclear_counts.csv",
        float_precision="round_trip",
        dtype={k: str for k in KEYS[:-1]},
    )
    physical = late.groupby(list(KEYS), as_index=False)[["count48", "count72"]].mean()
    scored = frame.merge(physical, on=list(KEYS), how="left", validate="one_to_one")
    scored["true_rate"] = log_rate(scored.count48, scored.count72)
    reports = {}
    for site, grp in scored[scored.true_rate.notna()].groupby("site"):
        losses = abs(grp[methods].to_numpy() - grp.true_rate.to_numpy()[:, None])
        values = weighted_mae(losses, grp.plate.to_numpy(), grp.drug.to_numpy())
        reports[site] = {
            "n": len(grp),
            "mae": dict(zip(methods, values.tolist())),
            "median_gate": float(grp.vehicle_gate.median()),
            "median_repeat_sd": float(grp.repeat_sd.median()),
            "severe_decline_sensitivity": {
                k: int(((grp[k] <= -1) & (grp.true_rate <= -1)).sum()) for k in methods
            },
        }
    save_immutable(out / "development.json", reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    study(a.root, a.source, a.out)
