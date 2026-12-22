"""Recover unfiltered instance counts from the published four-channel intestinal monolayer stack."""

import argparse
import csv
import hashlib
import io
import json
import struct
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def tiff_layout(header):
    if header[:4] != b"MM\x00*":
        raise ValueError("Unexpected native TIFF byte order or dialect")
    ifd = struct.unpack_from(">I", header, 4)[0]
    entries = struct.unpack_from(">H", header, ifd)[0]
    tags = {}
    for i in range(entries):
        tag, kind, number, raw = struct.unpack_from(">HHI4s", header, ifd + 2 + 12 * i)
        if kind in (3, 4) and number == 1:
            tags[tag] = struct.unpack(
                ">H" if kind == 3 else ">I", raw[:2] if kind == 3 else raw
            )[0]
        if tag == 270:
            offset = struct.unpack(">I", raw)[0]
            text = header[offset : offset + number].decode("ascii").strip("\x00\n")
    data = dict(row.split("=", 1) for row in text.splitlines() if "=" in row)
    if (
        tags[258] != 16
        or tags[259] != 1
        or tags[277] != 1
        or tags[278] != tags[257]
        or tags[279] != tags[256] * tags[257] * 2
    ):
        raise ValueError("Expected uncompressed unsigned 16-bit, single-strip planes")
    if (
        data["hyperstack"] != "true"
        or int(data["channels"]) != 4
        or int(data["frames"]) != 288
        or int(data["images"]) != 4 * 288
        or data["tunit"] != "min"
        or int(data["finterval"]) != 10
    ):
        raise ValueError("The original number of channels or elapsed clock changed")
    return {
        "offset": tags[273],
        "bytes": tags[279],
        "width": tags[256],
        "height": tags[257],
        "channels": 4,
        "frames": 288,
        "minutes": 10,
    }


def plane_range(layout, hour):
    frame = hour * 60 // layout["minutes"]
    if hour < 0 or hour * 60 % layout["minutes"] or frame >= layout["frames"]:
        raise ValueError("Hour is absent in original acquisition")
    start = layout["offset"] + (frame * layout["channels"] + 3) * layout["bytes"]
    return start, start + layout["bytes"] - 1


def label_count(image):
    if image.ndim != 2 or image.dtype.kind != "u":
        raise ValueError("Invalid native instance mask")
    ids = np.unique(image)
    positive = ids[ids > 0]
    if len(positive) < 2:
        raise ValueError("A binary or empty mask cannot identify individual nuclei")
    return len(positive)


def download(url, start, end, total):
    # The query string disambiguates cached Range requests through the same public redirect.
    request = urllib.request.Request(
        url + f"?byte_projection={start}-{end}",
        headers={"Range": f"bytes={start}-{end}"},
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                if (
                    reply.status != 206
                    or reply.getheader("Content-Range")
                    != f"bytes {start}-{end}/{total}"
                ):
                    raise ValueError(
                        "Publisher did not honor the exact native byte range"
                    )
                data = reply.read(end - start + 2)
            if len(data) != end - start + 1:
                raise OSError("Short original plane")
            return data
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def project(folder, phase, model=None):
    if phase == "late":
        if model is None:
            raise ValueError(
                "Missing complete numerical issue before target projection"
            )
        from repeat_native_growth_seal import verify

        receipt = verify(model, folder)
        if receipt["groups"] != 1:
            raise ValueError("Wrong single-acquisition forecast")
    hours = list(range(25)) if phase == "early" else [36]
    metadata = json.loads((folder / "zenodo.json").read_text())
    source = next(
        f for f in metadata["files"] if f["key"] == "MJC004 Pos1 Control 4C.tif"
    )
    layout = tiff_layout((folder / "header.bin").read_bytes())
    # The ImageJ stack is contiguous; the file can end with additional source TIFF directories.
    if layout["offset"] + layout["bytes"] * layout["frames"] * 4 > source["size"]:
        raise ValueError("Source file shorter than declared stack")

    def load(hour):
        first, last = plane_range(layout, hour)
        raw = download(source["links"]["self"], first, last, source["size"])
        image = np.frombuffer(raw, dtype=">u2").reshape(
            layout["height"], layout["width"]
        )
        count = label_count(image)
        # Instance labels should occupy extended regions. This rejects a fluorescence-intensity
        # plane where most neighboring non-background pixels carry different numeric values.
        adjacent = (image[:, 1:] > 0) & (image[:, :-1] > 0)
        agreement = float(np.mean(image[:, 1:][adjacent] == image[:, :-1][adjacent]))
        if agreement < 0.75:
            raise ValueError(f"Channel 4 appears to be intensity-valued: {agreement}")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("source.bin", raw)
        return (
            hour,
            count,
            buf.getvalue(),
            {
                "byte_range": [first, last],
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "adjacent_label_agreement": agreement,
            },
        )

    # Validate the first plane before issuing the remaining original requests.
    first = load(hours[0])
    rows = []
    ranges = {}
    with (
        ThreadPoolExecutor(3) as pool,
        zipfile.ZipFile(folder / f"{phase}_native_ranges.zip", "w") as archive,
    ):
        import itertools

        for hour, count, blob, info in itertools.chain(
            [first], pool.map(load, hours[1:])
        ):
            archive.writestr(f"{hour:02}_native_uint16.zip", blob)
            rows.append(
                [
                    "ChapelHill",
                    "MJC004",
                    "primary-intestinal-epithelium",
                    "Pos1",
                    "control",
                    "primary",
                    hour,
                    count,
                ]
            )
            ranges[str(hour)] = info
    path = folder / f"{phase}_counts.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "site",
                "acquisition",
                "line",
                "physical_group",
                "condition",
                "role",
                "hour",
                "count",
            ]
        )
        writer.writerows(rows)
    out = {
        "dataset": "10.5281/zenodo.11506667",
        "source_file": source["key"],
        "source_checksum": source["checksum"],
        "file_bytes": source["size"],
        "layout": layout,
        "hours": hours,
        "ranges": ranges,
        "counts_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (folder / f"{phase}_sources.json").write_text(json.dumps(out, indent=2) + "\n")


def descriptive_errors(names, forecasts, observed):
    errors = abs(forecasts - observed)
    return [
        {
            "name": names[i],
            "error": float(errors[i]),
            "rank": 1 + int((errors < errors[i] - 1e-12).sum()),
        }
        for i in np.argsort(errors, kind="stable")
    ]


def external_score(stage, source):
    from repeat_native_growth_seal import verify

    sealed = verify(stage, source)
    if sealed["groups"] != 1:
        raise ValueError("This external check has one original acquisition only")
    with (source / "late_counts.csv").open() as stream:
        late = list(csv.DictReader(stream))
    with (source / "early_counts.csv").open() as stream:
        early = list(csv.DictReader(stream))
    if (
        len(late) != 1
        or late[0]["hour"] != "36"
        or {r["hour"] for r in early} != {str(h) for h in range(25)}
    ):
        raise ValueError("Incorrect clock enrollment")
    current = next(float(r["count"]) for r in early if r["hour"] == "24")
    measured = float(late[0]["count"])
    ids = [
        late[0][key]
        for key in (
            "site",
            "acquisition",
            "line",
            "physical_group",
            "condition",
            "role",
        )
    ]
    if (
        hashlib.sha256((source / "late_counts.csv").read_bytes()).hexdigest()
        != json.loads((source / "late_sources.json").read_text())["counts_sha256"]
    ):
        raise ValueError("Published control truth changed")
    with np.load(stage / "forecasts.npz") as bank:
        if bank["group_id"].tolist() != [json.dumps(ids, separators=(",", ":"))]:
            raise ValueError("Forecast and acquisition differ")
        report = {
            "site": "UNC Chapel Hill",
            "acquisitions": 1,
            "fields": 1,
            "count24": current,
            "count36": measured,
            "nominees": [sealed["nominee"], sealed["historical_nominee"]],
            "methods": len(bank["names"]),
            "comparison": {},
        }
        for label, target, column in (
            ("log2", np.log2((measured + 1) / (current + 1)), "values"),
            ("count", measured, "counts"),
        ):
            report["comparison"][label] = descriptive_errors(
                bank["names"].tolist(), bank[column][:, 0], target
            )
    (stage / "scores.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("phase", choices=("early", "late", "seal", "score"))
    cli.add_argument("--model", type=Path)
    p = cli.parse_args()
    if p.phase in {"early", "late"}:
        project(p.folder, p.phase, p.model)
    elif p.phase == "seal":
        from repeat_native_growth_seal import seal

        seal(
            p.model,
            p.folder,
            folds=["chapelhill"],
            source_reader="repeat_native_growth_chapel_hill.py",
        )
    else:
        external_score(p.model, p.folder)
