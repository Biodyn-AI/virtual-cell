"""Project only registered minutes from public Warsaw/Bern and Curie ERK recordings."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PRE = (-6, -4, -2)
# Historical measurements for fitting the reporter's response shape.
CALIBRATION = (-6, -4, -2, 2, 4, 6, 8, 10)


def curie_clock(logged_frame):
    """Translate the authors' one-based MATLAB trajectory index to elapsed minutes."""
    return 2 * (logged_frame - 1)


def decision_clocks(pulses, first_minute, development=False):
    ordered = list(pulses)
    if not ordered or sorted(set(ordered)) != ordered:
        raise ValueError("Invalid acquisition pulse order")
    split = len(ordered) if development else 2 * len(ordered) // 5
    boundary = np.inf if development else ordered[split] - 6
    events = {"calibration": [], "held": []}
    for i, minute in enumerate(ordered):
        earliest = ordered[i - 1] if i else first_minute
        if minute - earliest < 20 or (
            i + 1 < len(ordered) and ordered[i + 1] - minute <= 10
        ):
            continue
        if i >= split:
            events["held"].append(minute)
        elif minute + 10 < boundary:
            events["calibration"].append(minute)
    return events


def phase_minutes(events, stage, alignment_sensitivity=False):
    history = {p + delta for p in events["calibration"] for delta in CALIBRATION}
    before = {p + delta for p in events["held"] for delta in PRE}
    after = {p + 10 for p in events["held"]}
    if alignment_sensitivity:
        # A second predeclared reading uses the raw instrument frame number
        # directly. Check that neither interpretation exposes the other's target.
        history |= {minute + 2 for minute in history}
        before |= {minute + 2 for minute in before}
        after |= {minute + 2 for minute in after}
    if (history | before) & after:
        raise ValueError("An outcome minute overlaps a historical or query feature")
    if stage == "early":
        return history | before
    if stage == "held":
        return after
    raise ValueError("Unknown observation stage")


def unique_matches(tracks, objects):
    """Apply the published squared-distance rule and retain one-to-one matches."""
    objects = np.ceil(np.asarray(objects))
    tracks = np.asarray(tracks)
    if not len(tracks) or not len(objects):
        return np.array([], int), np.array([], int)
    near = cKDTree(objects).query_ball_point(tracks, r=np.sqrt(2))
    pairs = [
        (i, j)
        for i, subset in enumerate(near)
        for j in subset
        if np.sum((tracks[i] - objects[j]) ** 2) < 2
    ]
    if not pairs:
        return np.array([], int), np.array([], int)
    t, o = np.asarray(pairs).T
    keep = (np.bincount(t)[t] == 1) & (np.bincount(o)[o] == 1)
    return t[keep], o[keep]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def registry(source):
    clocks = json.loads((source / "Bern_binary_physical_clocks.json").read_text())
    members = {}
    for name, row in clocks.items():
        rep = row["replicate"]
        pulses = row["physical_pulses"]
        members[Path(name).stem] = {
            "site": "Warsaw_Bern",
            "acquisition": f"rep{rep}",
            "file": name,
            "pulses": pulses,
            "levels": [1.0] * len(pulses),
            "events": decision_clocks(
                pulses, row["first_minute"], development=rep == 1
            ),
        }
    for batch, positions in (("Main15Rep", 2), ("Main20Rep", 3)):
        log = np.loadtxt(source / f"Curie_{batch}_LightStimuliLog.txt", delimiter=",")
        pulses = curie_clock(log[:, 0].astype(int)).tolist()
        levels = (log[:, 1] * log[:, 2]).tolist()
        for pos in range(1, positions + 1):
            field = f"{batch}_StagePos{pos}"
            members[field] = {
                "site": "Curie",
                "acquisition": batch,
                "file": field,
                "pulses": pulses,
                "levels": levels,
                "events": decision_clocks(pulses, 0),
            }
    return members


def bern_rows(path, member, allowed):
    names = ["time_in_minutes", "track_id", "nuc_ERKKTR_intensity_mean"]
    pieces = []
    with zipfile.ZipFile(path) as archive, archive.open(member) as stream:
        # Convert intensity strings only after selecting the admissible acquisition minutes.
        for chunk in pd.read_csv(
            stream, usecols=names, dtype={names[-1]: str}, chunksize=100000
        ):
            selected = chunk.loc[chunk[names[0]].isin(allowed), names].copy()
            selected[names[-1]] = pd.to_numeric(selected[names[-1]], errors="raise")
            pieces.append(selected)
    table = pd.concat(pieces, ignore_index=True)
    table.columns = ["minute", "track", "nucleus"]
    if table.duplicated(["minute", "track"]).any():
        raise ValueError("Repeated native track and clock")
    return table, {"registered_samples": len(table)}


def curie_rows(source, field, allowed, include_ring=False):
    files = [
        source / f"Curie_{field}_{suffix}.csv"
        for suffix in ("NucleiIDs", "ERKintensities")
    ]
    track_names = ["frame", "trackId", "Object_Center_0", "Object_Center_1"]
    intensity_names = [
        "timestep",
        "Center of the object_0",
        "Center of the object_1",
        "Mean Intensity",
    ]
    if include_ring:
        intensity_names.append("Mean Intensity in neighborhood")
    # Read each original row's frame first. Future nuclear intensities never enter a numeric array.
    tables = []
    for path, names in zip(files, (track_names, intensity_names), strict=True):
        blocks = []
        for chunk in pd.read_csv(
            path, usecols=names, dtype={c: str for c in names[1:]}, chunksize=100000
        ):
            earlier = chunk.loc[(2 * chunk[names[0]]).isin(allowed), names]
            if not earlier.empty:
                blocks.append(earlier.apply(pd.to_numeric, errors="raise"))
        tables.append(
            pd.concat(blocks, ignore_index=True)
            if blocks
            else pd.DataFrame(columns=names)
        )
    positions, intensity = tables
    output = []
    audit = {
        "tracking_rows": len(positions),
        "segmented_objects": len(intensity),
        "unique_pairs": 0,
        "repeated_track_rows": 0,
    }
    intensity_groups = intensity.groupby("timestep")
    for clock, tracks in positions.groupby("frame"):
        if clock not in intensity_groups.groups:
            continue
        nuclei = intensity_groups.get_group(clock)
        ids = tracks.trackId.to_numpy(dtype=float)
        xy = tracks[track_names[2:]].to_numpy(dtype=float)
        centers = nuclei[intensity_names[1:3]].to_numpy(dtype=float)
        # Curie's native tracker uses -1 for objects without an assigned lineage.
        good_tracks = np.flatnonzero(
            np.isfinite(xy).all(axis=1) & np.isfinite(ids) & (ids > 0)
        )
        good_objects = np.flatnonzero(np.isfinite(centers).all(axis=1))
        ti, oi = unique_matches(xy[good_tracks], centers[good_objects])
        ti, oi = good_tracks[ti], good_objects[oi]
        # A tracker can assign the same ID twice in one frame. It has no unique nuclear observation.
        duplicate = pd.Series(ids).duplicated(keep=False).to_numpy()[ti]
        audit["repeated_track_rows"] += int(duplicate.sum())
        ti, oi = ti[~duplicate], oi[~duplicate]
        audit["unique_pairs"] += len(ti)
        output.append(
            pd.DataFrame(
                {
                    "minute": int(2 * clock),
                    "track": ids[ti].astype(int),
                    "nucleus": nuclei["Mean Intensity"].to_numpy(dtype=float)[oi],
                    **(
                        {
                            "ring": nuclei["Mean Intensity in neighborhood"].to_numpy(
                                dtype=float
                            )[oi]
                        }
                        if include_ring
                        else {}
                    ),
                }
            )
        )
    return (
        pd.concat(output, ignore_index=True)
        if output
        else pd.DataFrame(columns=["minute", "track", "nucleus"])
    ), audit


def project_early(source, out):
    fields = registry(source)
    archive = source / "Bern_pulse_source.zip"
    receipt = json.loads((source / "Bern_pulse_source_receipt.json").read_text())
    if digest(archive) != receipt["sha256"]:
        raise ValueError("Changed original Warsaw/Bern archive")
    out.mkdir(exist_ok=True, parents=True)
    index = {}
    for field, info in fields.items():
        allowed = phase_minutes(info["events"], "early", info["site"] == "Curie")
        folder = out / field
        folder.mkdir(exist_ok=True)
        record = folder / "source_registry.json"
        if record.exists():
            saved = json.loads(record.read_text())
            if (
                saved["field"] != info
                or digest(folder / "early.csv.gz") != saved["early_sha256"]
            ):
                raise ValueError("Existing field registry differs")
        else:
            hashes = {}
            if info["site"] == "Warsaw_Bern":
                hashes[archive.name] = receipt["sha256"]
                rows, counts = bern_rows(archive, info["file"], allowed)
            else:
                # The official manifest gives deposited sizes. Acquisition checksums pin the local originals.
                for suffix in ("NucleiIDs", "ERKintensities"):
                    raw = source / f"Curie_{field}_{suffix}.csv"
                    checks = list(source.glob(raw.name + ".*receipt.json"))
                    if not checks:
                        raise ValueError(
                            f"No original acquisition receipt for {raw.name}"
                        )
                    hashes[raw.name] = digest(raw)
                    if any(
                        json.loads(p.read_text())["sha256"] != hashes[raw.name]
                        for p in checks
                    ):
                        raise ValueError("Source acquisition changed")
                rows, counts = curie_rows(source, field, allowed)
            if not set(rows.minute) <= allowed:
                raise ValueError("A forbidden minute passed the source projector")
            rows.to_csv(
                folder / "early.csv.gz",
                index=False,
                compression={"method": "gzip", "mtime": 0},
            )
            saved = {
                "field": info,
                "source_sha256": hashes,
                "counts": counts,
                "early_sha256": digest(folder / "early.csv.gz"),
            }
            record.write_text(json.dumps(saved, indent=2) + "\n")
        index[field] = digest(record)
        print(field, saved["counts"], flush=True)
    (out / "early_registry.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    project_early(args.source, args.output)
