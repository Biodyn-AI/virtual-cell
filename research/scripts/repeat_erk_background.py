"""Measure background in the actual earlier Curie ERK images and test optical attenuation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy.spatial import cKDTree

from repeat_dry_mass_score import immutable
from repeat_erk_pulse_source import curie_rows, digest
from repeat_erk_receptor import disk_means, historical_rows, rank_agreement


def sampled_pulses(info):
    doses = dict(zip(info["pulses"], info["levels"], strict=True))
    earlier = info["events"]["calibration"]
    selected = set()
    for level in sorted(set(doses.values())):
        rows = [t for t in earlier if doses[t] == level]
        if rows:
            selected.update((rows[0], rows[-1]))
    if max(selected) + 10 >= min(info["events"]["held"]) - 6:
        raise ValueError("Selected reporter frames reach the later study")
    return sorted(selected)


def background_pixels(image, centers):
    yy, xx = np.mgrid[0 : image.shape[0] : 4, 0 : image.shape[1] : 4]
    points = np.column_stack([xx.ravel(), yy.ravel()])
    if len(centers):
        distance = cKDTree(centers).query(points)[0]
        values = image[yy.ravel()[distance > 25], xx.ravel()[distance > 25]]
    else:
        values = np.array([], dtype=image.dtype)
    stats = np.percentile(values, [5, 50, 20]) if len(values) >= 256 else [np.nan] * 3
    return {
        "distant_pixels": len(values),
        "grid_pixels": len(points),
        "background_p05": stats[0],
        "background_median": stats[1],
        "background_p20": stats[2],
        "frame_p05": float(np.percentile(image, 5)),
    }


def matched_changes(readings, background):
    adjusted = readings - np.asarray(background)
    valid = (
        np.isfinite(readings) & (readings > 0) & np.isfinite(adjusted) & (adjusted > 0)
    ).all(axis=1)

    def changes(values):
        return np.log2(np.median(values[valid, :3], axis=1) / values[valid, 3])

    return valid, changes(readings), changes(adjusted)


def measure_field(folder, source, physical):
    field = folder.name
    info = json.loads((folder / "source_registry.json").read_text())["field"]
    pulses = sampled_pulses(info)
    clocks = sorted({t + lag for t in pulses for lag in (-6, -4, -2, 10)})
    name = field.replace("_", "") + (
        "_ERK.tif" if field.startswith("Main15") else "_ERKKTR.tif"
    )
    movie = source / ("Curie_" + name)
    transfer = json.loads(
        movie.with_name(movie.name + ".range_receipt.json").read_text()
    )
    if (
        digest(movie) != transfer["sha256"]
        or movie.stat().st_size != transfer["publisher_bytes"]
    ):
        raise ValueError("Native ERK movie differs from the original transfer")
    for suffix in ("NucleiIDs", "ERKintensities"):
        n = field + "_" + suffix + ".csv"
        if digest(source / ("Curie_" + n)) != physical[n]["sha256"]:
            raise ValueError("Original nuclear object measurements changed")
    coords = ["Object_Center_0", "Object_Center_1"]
    centers = historical_rows(
        source / ("Curie_" + field + "_NucleiIDs.csv"),
        "frame",
        ["trackId", *coords],
        clocks,
    )
    original, _ = curie_rows(source, field, set(clocks))
    published = original.pivot(index="track", columns="minute", values="nucleus")
    raw_series = []
    frame_stats = []
    with tifffile.TiffFile(movie) as tiff:
        for minute in clocks:
            if minute % 2 or minute // 2 >= len(tiff.pages):
                raise ValueError("Missing native primary frame")
            image = tiff.pages[minute // 2].asarray()
            if image.ndim != 2 or image.dtype != np.uint16:
                raise ValueError("Different native imaging representation")
            tr = centers[minute].dropna(subset=coords)
            stat = background_pixels(image, tr[coords].to_numpy())
            valid = tr[tr.trackId > 0]
            valid = valid[
                ~(
                    valid.trackId.duplicated(keep=False)
                    | valid.duplicated(coords, keep=False)
                )
            ]
            raw = pd.Series(
                disk_means(image, valid[coords].to_numpy(), 5),
                index=valid.trackId.astype(int),
                name=minute,
            )
            reference = published[minute].reindex(raw.index)
            matched = (raw > 0) & (reference > 0)
            stat.update(
                field=field,
                minute=minute,
                raw_object_pairs=int(matched.sum()),
                spearman=rank_agreement(raw[matched], reference[matched]),
                raw_to_published_ratio=(raw[matched] / reference[matched]).median(),
                raw_minus_published=(raw[matched] - reference[matched]).median(),
            )
            raw_series.append(raw)
            frame_stats.append(stat)
    frames = pd.DataFrame(frame_stats).set_index("minute", drop=False)
    disks = pd.concat(raw_series, axis=1)
    passing = (
        frames.spearman.median() >= 0.70
        and 0.8 <= frames.raw_to_published_ratio.median() <= 1.25
    )
    records = []
    for pulse in pulses:
        times = [pulse + d for d in (-6, -4, -2, 10)]
        for endpoint, panel in (("disk", disks), ("published", published)):
            if endpoint == "published" and not passing:
                continue
            observed = panel.reindex(columns=times).to_numpy()
            complete = (np.isfinite(observed) & (observed > 0)).all(axis=1)
            for kind in (
                "background_median",
                "background_p05",
                "background_p20",
                "frame_p05",
            ):
                background = frames.loc[times, kind].to_numpy()
                valid, raw, corrected = matched_changes(observed, background)
                records.append(
                    {
                        "field": field,
                        "acquisition": info["acquisition"],
                        "pulse": pulse,
                        "dose": info["levels"][info["pulses"].index(pulse)],
                        "endpoint": endpoint,
                        "background": kind,
                        "original_positive": int(complete.sum()),
                        "positive_after_subtraction": int(valid.sum()),
                        "background_available": bool(np.isfinite(background).all()),
                        "raw_change": float(np.median(raw)) if len(raw) else np.nan,
                        "corrected_change": (
                            float(np.median(corrected)) if len(corrected) else np.nan
                        ),
                    }
                )
    return frames.reset_index(drop=True), pd.DataFrame(records), transfer, bool(passing)


def run(root, source):
    physical = json.loads((root / "source_physical.json").read_text())["Curie"]["files"]
    dest = root / "repro/reporter_background"
    dest.mkdir(exist_ok=True)
    validation = {}
    all_events = []
    for folder in sorted((root / "fields").glob("Main*")):
        frames, events, transfer, passing = measure_field(folder, source, physical)
        path = dest / (folder.name + "_frames.csv")
        frames.to_csv(path, index=False)
        ep = dest / (folder.name + "_pulses.csv")
        events.to_csv(ep, index=False)
        validation[folder.name] = {
            "source": transfer,
            "frames_sha256": digest(path),
            "pulses_sha256": digest(ep),
            "original_scale_accepted": passing,
            "frames": len(frames),
            "medians": json.loads(
                frames[
                    [
                        "distant_pixels",
                        "grid_pixels",
                        "background_median",
                        "frame_p05",
                        "spearman",
                        "raw_to_published_ratio",
                        "raw_minus_published",
                    ]
                ]
                .median()
                .to_json()
            ),
        }
        all_events.append(events)
    combined = pd.concat(all_events, ignore_index=True)
    summary = []
    for (acq, endpoint, bg), part in combined.groupby(
        ["acquisition", "endpoint", "background"]
    ):
        by_pulse = part.groupby("pulse")[["raw_change", "corrected_change"]].mean()
        summary.append(
            {
                "acquisition": acq,
                "endpoint": endpoint,
                "background": bg,
                "field_pulses": len(part),
                "scorable_pulses": int(by_pulse.corrected_change.notna().sum()),
                "positive_before": int(part.original_positive.sum()),
                "positive_after": int(part.positive_after_subtraction.sum()),
                **json.loads(by_pulse.mean().to_json()),
            }
        )
    immutable(
        dest / "summary.json",
        {
            "design": digest(root / "repro/reporter_background_check.md"),
            "fields": validation,
            "historical": summary,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("source", type=Path)
    args = cli.parse_args()
    run(args.root, args.source)
