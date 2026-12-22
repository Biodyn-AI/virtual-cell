"""Extract common object and occupancy measurements from a single grayscale field."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
import zlib
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi


def measure(source):
    image = np.asarray(source, dtype=np.float32)
    if image.ndim != 2 or min(image.shape) < 32 or not np.isfinite(image).all():
        raise ValueError(
            "Expected a finite two-dimensional field of at least 32 pixels"
        )
    scale = min(1.0, 512 / max(image.shape))
    if scale < 1:
        image = ndi.zoom(image, scale, order=1, prefilter=False)
    low, high = np.percentile(image, [1, 99])
    image = np.clip((image - low) / max(float(high - low), 1e-8), -2, 3)
    field_area = image.size
    features = {"source_width": source.shape[1], "source_height": source.shape[0]}
    for r in (2, 4, 8, 16, 24):
        inner = ndi.gaussian_filter(image, r / 2)
        outer = ndi.gaussian_filter(image, r * 1.5)
        band = inner - outer
        base = np.median(band)
        noise = max(float(np.median(np.abs(band - base))) * 1.4826, 0.008)
        signal = (band - base) / noise
        for k, values in [("bright", signal), ("dark", -signal)]:
            maximum = values == ndi.maximum_filter(values, size=2 * r + 1)
            for threshold in (1, 2, 4):
                _, n = ndi.label(maximum & (values > threshold))
                features[f"peak_{k}_r{r}_t{threshold}"] = n
        for threshold in (1, 2, 4):
            foreground = np.abs(signal) > threshold
            features[f"area_r{r}_t{threshold}"] = float(
                foreground.mean() * field_area / (np.pi * r * r)
            )
        features[f"texture_r{r}"] = float(np.abs(band).mean())
    return features


def select_history(rows, nper):
    grouped = {}
    for r in rows:
        grouped.setdefault((r["site"], r["group"]), []).append(r)

    def rank(r):
        return hashlib.sha256(("f47/history/" + r["field"]).encode()).digest()

    return [r for key in sorted(grouped) for r in sorted(grouped[key], key=rank)[:nper]]


def historical_records(analyses):
    stage = analyses / "2026-12-07-repeat-area-nuclei-feasibility"
    prior = analyses / "2026-12-07-repeat-three-clock-growth" / "receiving"
    source = analyses / "2026-12-07-repeat-density-growth" / "source" / "sartorius"
    fields = stage / "Munich" / "early_brightfield" / "fields"
    # Fix one clock per field independently of counts; repeated movie frames never cross groups.
    munich = []
    with (prior / "munich.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["date"] + "_" + row["field"]
            raw = fields / key
            if not (raw / "early_source.json").exists():
                continue
            slot = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") % 3
            hour = (0, 12, 24)[slot]
            munich.append(
                {
                    "site": "Munich",
                    "group": row["date"],
                    "field": key,
                    "role": "historical",
                    "count": int(row["count" + str(hour)]),
                    "hour": hour,
                    "image": str(raw / f"hour_{hour:02}.zlib"),
                    "meta": str(raw / "early_source.json"),
                }
            )
    sartorius = []
    for line in ["A172", "A549"]:
        archive = stage / "history" / f"{line}-phase.zip"
        counts = json.loads((source / (line + ".json")).read_text())
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                name = Path(member).name
                if name not in counts:
                    continue
                well = name.split("_", 1)[0].split("-")[0]
                sartorius.append(
                    {
                        "site": "Sartorius",
                        "group": line + "_" + well,
                        "field": line + "_" + name,
                        "role": "historical",
                        "count": int(counts[name]),
                        "image": member,
                        "archive": str(archive),
                    }
                )
    return select_history(munich, 24) + select_history(sartorius, 4)


def history_plane(row):
    if row["site"] == "Munich":
        spec = next(
            x
            for x in json.loads(Path(row["meta"]).read_text())["clocks"]
            if x["hour"] == row["hour"]
        )
        raw = zlib.decompress(Path(row["image"]).read_bytes())
        if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
            raise ValueError("Historical Munich pixel checksum differs")
        return np.frombuffer(raw, dtype=np.uint8).reshape(
            (spec["height"], spec["width"])
        )
    from PIL import Image

    with (
        zipfile.ZipFile(row["archive"]) as z,
        Image.open(io.BytesIO(z.read(row["image"]))) as im,
    ):
        return np.array(im.convert("L"))


def save_plane(path, plane):
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as previous:
                if np.array_equal(previous["brightfield"], plane):
                    return
        except (ValueError, OSError, zipfile.BadZipFile):
            pass
    # The canonical cache becomes visible only after a complete verified source projection.
    piece = path.with_suffix(".partial")
    with piece.open("wb") as stream:
        np.savez_compressed(stream, brightfield=plane)
    piece.replace(path)


def history(analyses, stage):
    rows = historical_records(analyses)
    root = stage / "history"
    root.mkdir(parents=True, exist_ok=True)
    (root / "roster.json").write_text(json.dumps(rows, indent=2) + "\n")
    for index, row in enumerate(rows):
        plane = history_plane(row)
        saved = root / (row["field"] + ".npz")
        feat = root / (row["field"] + ".json")
        save_plane(saved, plane)
        if not feat.exists():
            feat.write_text(json.dumps(measure(plane)) + "\n")
        if index % 20 == 0:
            print(index, len(rows), flush=True)


def observed(stage):
    for src in sorted((stage / "observed").glob("*/*.npz")):
        target = stage / "features" / src.parent.name / (src.stem + ".json")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with np.load(src) as f:
                features = measure(f["brightfield"])
            target.write_text(json.dumps(features) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("--history", type=Path)
    a = p.parse_args()
    history(a.history, a.stage) if a.history else observed(a.stage)
