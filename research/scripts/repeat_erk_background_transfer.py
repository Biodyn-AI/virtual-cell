"""Test whether camera background improves pulse-response forecasts across two Curie recordings."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_erk_pulse_source import digest


def optical_response(corrected, signal_fraction):
    """Project the intracellular fold change onto the raw camera intensity scale."""
    f = np.clip(signal_fraction, 0, 1)
    return -np.log2(1 - f + f * np.exp2(-corrected))


def donor_template(train, doses, omit=None, match=True):
    history = train if omit is None else train[train.pulse != omit]
    # Field and pulse means avoid letting denser fields supply more votes.
    daily = (
        history.groupby(["dose", "pulse", "field"])[["raw", "corrected"]]
        .median()
        .groupby(["dose", "pulse"])
        .mean()
    )
    by_dose = daily.groupby("dose").mean()
    if not match:
        return np.tile(daily.mean().to_numpy(), (len(doses), 1)).T
    return np.stack(
        [
            np.interp(np.log(doses), np.log(by_dose.index), by_dose[col])
            for col in ("raw", "corrected")
        ]
    )


def extract(root, source, folder):
    import tifffile
    from repeat_erk_background import sampled_pulses
    from repeat_erk_receptor import disk_means, historical_rows

    field = folder.name
    info = json.loads((folder / "source_registry.json").read_text())["field"]
    pulses = sampled_pulses(info)
    clocks = sorted({p + lag for p in pulses for lag in (-6, -4, -2, 10)})
    movie = source / (
        "Curie_"
        + field.replace("_", "")
        + ("_ERK.tif" if field.startswith("Main15") else "_ERKKTR.tif")
    )
    receipt = json.loads(
        movie.with_name(movie.name + ".range_receipt.json").read_text()
    )
    if digest(movie) != receipt["sha256"]:
        raise ValueError("Changed optical waveform source")
    centers_name = field + "_NucleiIDs.csv"
    centers_path = source / ("Curie_" + centers_name)
    physical = json.loads((root / "source_physical.json").read_text())["Curie"][
        "files"
    ][centers_name]
    if digest(centers_path) != physical["sha256"]:
        raise ValueError("Changed tracked cells")
    xkey, ykey = "Object_Center_0", "Object_Center_1"
    by_min = historical_rows(centers_path, "frame", ["trackId", xkey, ykey], clocks)
    frames_path = root / "repro/reporter_background" / (field + "_frames.csv")
    frames = pd.read_csv(frames_path).set_index("minute")
    if set(frames.index) != set(clocks):
        raise ValueError("Different historical clocks")
    columns = {}
    with tifffile.TiffFile(movie) as tiff:
        for clock in clocks:
            frame = by_min[clock].dropna(subset=[xkey, ykey])
            frame = frame.loc[frame.trackId > 0]
            frame = frame[
                ~(
                    frame.trackId.duplicated(keep=False)
                    | frame.duplicated([xkey, ykey], keep=False)
                )
            ]
            values = disk_means(
                tiff.pages[clock // 2].asarray(), frame[[xkey, ykey]].to_numpy(), 5
            )
            columns[clock] = pd.Series(values, index=frame.trackId.astype(int))
    disk = pd.DataFrame(columns)
    samples = []
    dose = dict(zip(info["pulses"], info["levels"], strict=True))
    for pulse in pulses:
        times = [pulse + v for v in (-6, -4, -2, 10)]
        m = disk[times].to_numpy()
        bg = frames.loc[times, "background_median"].to_numpy()
        enrolled = (np.isfinite(m[:, :3]) & (m[:, :3] > 0)).all(axis=1)
        if not np.isfinite(bg[:3]).all():
            raise ValueError("Missing early camera background")
        tracks = disk.index[enrolled].to_numpy()
        m = m[enrolled]
        early = np.median(m[:, :3], axis=1)
        effective = np.median(m[:, :3] - bg[:3], axis=1)
        valid = np.isfinite(m[:, 3]) & (m[:, 3] > 0)
        raw = np.full(len(m), np.nan)
        raw[valid] = np.log2(early[valid] / m[valid, 3])
        corrected = np.full(len(m), np.nan)
        ok = valid & np.isfinite(bg[3]) & ((m - bg) > 0).all(axis=1)
        corrected[ok] = np.log2(effective[ok] / (m[ok, 3] - bg[3]))
        sample = pd.DataFrame(
            {
                "field": field,
                "acquisition": info["acquisition"],
                "pulse": pulse,
                "dose": dose[pulse],
                "track": tracks,
                "f": np.clip(effective / early, 0, 1),
                "trend": np.log2(m[:, 2] / m[:, 0]),
                "raw": raw,
                "corrected": corrected,
            }
        )
        for i in range(3):
            sample["pre" + str(i)] = m[:, i]
            sample["background" + str(i)] = bg[i]
        samples.append(sample)
    return pd.concat(samples, ignore_index=True)


def design(train, receiver, fit):
    raw = np.empty(len(receiver))
    corrected = np.empty(len(receiver))
    folds = (
        receiver.groupby("pulse").indices if fit else {None: np.arange(len(receiver))}
    )
    for omit, idx in folds.items():
        raw[idx], corrected[idx] = donor_template(
            train, receiver.dose.to_numpy()[idx], omit=omit
        )
    features = receiver[
        [
            "dose",
            "pre0",
            "pre1",
            "pre2",
            "background0",
            "background1",
            "background2",
            "f",
            "trend",
        ]
    ].copy()
    levels = np.sort(receiver.dose.unique())
    features["dose_rank"] = np.searchsorted(levels, receiver.dose)
    features["donor_raw"] = raw
    features["donor_corrected"] = corrected
    anchor = optical_response(corrected, receiver.f.to_numpy())
    features["optical_anchor"] = anchor
    return features.to_numpy(), raw, corrected, anchor


def forecasts(train, receiver):
    from repeat_rna_splicing_issue import conventional_estimators

    x, _, _, anchor = design(train, train, True)
    q, raw, corrected, future = design(train, receiver, False)
    all_raw, all_corrected = donor_template(
        train, receiver.dose.to_numpy(), match=False
    )
    ranks = np.searchsorted(np.sort(receiver.dose.unique()), receiver.dose)
    rank_raw, rank_corrected = donor_template(
        train, np.sort(train.dose.unique())[ranks]
    )
    out = {
        "rank_raw": rank_raw,
        "rank_corrected_with_camera": optical_response(
            rank_corrected, receiver.f.to_numpy()
        ),
        "camera_transfer": future,
        "dose_raw": raw,
        "dose_corrected": corrected,
        "raw_with_camera": optical_response(raw, receiver.f.to_numpy()),
        "pooled_raw": all_raw,
        "pooled_corrected_with_camera": optical_response(
            all_corrected, receiver.f.to_numpy()
        ),
        "zero": np.zeros(len(q)),
    }
    seen = train.raw.notna().to_numpy()
    for mode, base, offset in (
        ("direct", np.zeros(len(x)), 0),
        ("residual", anchor, future),
    ):
        bank = conventional_estimators(seen.sum())
        for model in (
            "ridge",
            "extra_trees",
            "hist_squared_error",
            "hist_absolute_error",
        ):
            out[mode + "/" + model] = (
                bank[model].fit(x[seen], (train.raw.to_numpy() - base)[seen]).predict(q)
                + offset
            )
        out[mode + "/blend"] = np.mean(
            [
                out[mode + "/" + k]
                for k in (
                    "ridge",
                    "extra_trees",
                    "hist_squared_error",
                    "hist_absolute_error",
                )
            ],
            axis=0,
        )
    return pd.DataFrame(out, index=receiver.index)


def score_study(held, issued):
    obs = held.raw.notna()
    losses = issued.loc[obs].sub(held.raw[obs], axis=0).abs()
    pooled = losses.groupby([held.pulse, held.field]).mean().groupby("pulse").mean()
    mean = pooled.mean()
    contrasts = pooled.sub(pooled.camera_transfer, axis=0)
    n = len(pooled)
    draws = 32768
    frequencies = (
        np.random.default_rng(413).multinomial(n, np.full(n, 1 / n), size=draws) / n
    )
    simulated = frequencies @ contrasts.to_numpy()
    other = contrasts.columns != "camera_transfer"
    donor = held.groupby("pulse").dose.first().reindex(pooled.index)
    return {
        "enrolled": len(held),
        "measured": int(obs.sum()),
        "pulses": n,
        "fields": held.field.nunique(),
        "all_methods": {
            k: {
                "mae": float(mean[k]),
                "paired95": np.quantile(simulated[:, j], [0.025, 0.975]).tolist(),
            }
            for j, k in enumerate(contrasts.columns)
        },
        "strongest_other": mean.drop("camera_transfer").idxmin(),
        "versus_reselected_95": np.quantile(
            simulated[:, other].min(axis=1), [0.025, 0.975]
        ).tolist(),
        "delete_one_reselected": [
            float((contrasts.drop(i).drop(columns="camera_transfer")).mean().min())
            for i in pooled.index
        ],
        "dose_errors": {
            str(k): v for k, v in pooled.groupby(donor).mean().to_dict("index").items()
        },
    }


if __name__ == "__main__":
    from repeat_dry_mass_score import immutable

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("extract", "score"))
    cli.add_argument("root", type=Path)
    cli.add_argument("source", type=Path)
    opt = cli.parse_args()
    root = opt.root
    out = root / "repro/optical_transfer"
    out.mkdir(exist_ok=True)
    if opt.stage == "extract":
        for folder in sorted((root / "fields").glob("Main*")):
            dest = out / (folder.name + ".csv.gz")
            if dest.exists():
                continue
            table = extract(root, opt.source, folder)
            table.to_csv(dest, index=False, compression={"method": "gzip", "mtime": 0})
            print(folder.name, len(table), flush=True)
    else:
        paths = sorted(out.glob("Main*Rep_StagePos*.csv.gz"))
        if len(paths) != 5:
            raise ValueError("Missing field")
        samples = pd.concat(
            [pd.read_csv(p, float_precision="round_trip") for p in paths],
            ignore_index=True,
        )
        sections = {}
        for lab in sorted(samples.acquisition.unique()):
            test = samples[samples.acquisition == lab].reset_index(drop=True)
            train = samples[samples.acquisition != lab].reset_index(drop=True)
            pred = forecasts(train, test)
            if not np.isfinite(pred.to_numpy()).all():
                raise ValueError("Missing forecast")
            dest = out / (lab + "_forecasts.csv.gz")
            pd.concat([test[["field", "pulse", "track"]], pred], axis=1).to_csv(
                dest, index=False, compression={"method": "gzip", "mtime": 0}
            )
            exact = test.dose.isin(train.dose.unique())
            inside = test.dose.between(train.dose.min(), train.dose.max())
            sections[lab] = {}
            for name, mask in (
                ("primary_exact_doses", exact),
                ("all_doses", np.ones(len(test), bool)),
                ("interior_unmatched_doses", inside & ~exact),
                ("outside_donor_range", ~inside),
            ):
                sections[lab][name] = (
                    score_study(test.loc[mask], pred.loc[mask])
                    if np.any(mask)
                    else {"enrolled": 0}
                )

        immutable(
            out / "summary.json",
            {
                "historical_single_lab": True,
                "dose_support_plan": digest(
                    root / "repro/optical_transfer_dose_support.md"
                ),
                "design": digest(root / "repro/optical_transfer_plan.md"),
                "sources": {p.name: digest(p) for p in paths},
                "acquisitions": sections,
            },
        )
