"""Project only full brightfield frames and the registered calibration counts from native deposits."""

import argparse
import hashlib
import io
import json
import struct
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import tifffile


def permitted_reference(row):
    return row["role"] == "calibration"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class ReadRanges(io.RawIOBase):
    def __init__(self, size, fetch, block=8192):
        self.size, self.fetch, self.block = size, fetch, block
        self.position, self.start, self.cache = 0, 0, b""
        self.name = "native.ome.tif"

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = (0, self.position, self.size)[whence]
        if base + offset < 0:
            raise ValueError("Seek before object")
        self.position = base + offset
        return self.position

    def read(self, size=-1):
        start = self.position
        end = self.size if size < 0 else min(start + size, self.size)
        if start >= end:
            return b""
        if start < self.start or end > self.start + len(self.cache):
            stop = min(self.size, max(end, start + self.block))
            self.cache = self.fetch(start, stop - 1)
            if len(self.cache) != stop - start:
                raise OSError("Original object returned a short range")
            self.start = start
        self.position = end
        return self.cache[start - self.start : end - self.start]


def range_access(session, url, size, etag=None):
    def fetch(start, end):
        for attempt in range(5):
            try:
                headers = {"Range": f"bytes={start}-{end}"}
                if etag:
                    headers["If-Match"] = '"' + etag + '"'
                # Explicit range in the query also protects against caches that omit HTTP Vary: Range.
                response = session.get(
                    url,
                    params={"f47range": f"{start}-{end}"},
                    headers=headers,
                    timeout=(12, 45),
                )
                response.raise_for_status()
                if (
                    response.status_code != 206
                    or response.headers.get("Content-Range")
                    != f"bytes {start}-{end}/{size}"
                ):
                    raise OSError(f"Unexpected HTTP range for {url}")
                if len(response.content) != end + 1 - start:
                    raise OSError("Short native byte range")
                return response.content
            except (requests.RequestException, OSError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)

    return fetch


def brightfield_page(pixels):
    channels = pixels.findall("{*}Channel")
    bright = [
        i
        for i, c in enumerate(channels)
        if any(
            token in c.get(attribute, "").lower()
            for attribute in ("Name", "Fluor", "IlluminationType")
            for token in ("bright", "transmitted")
        )
    ]
    if len(bright) != 1:
        raise ValueError("Native OME did not name exactly one brightfield channel")
    middle = int(pixels.get("SizeZ")) // 2
    pages = [
        int(p.get("IFD", "0"))
        for p in pixels.findall("{*}TiffData")
        if int(p.get("FirstC", "0")) == bright[0]
        and int(p.get("FirstZ", "0")) == middle
        and int(p.get("FirstT", "0")) == 0
    ]
    if len(pages) != 1:
        raise ValueError("Ambiguous native OME middle plane")
    return pages[0]


def single_plane(reader):
    with tifffile.TiffFile(reader) as tif:
        xml = tif.pages[0].description
        px = ET.fromstring(xml).find(".//{*}Pixels")
        index = brightfield_page(px)
        page = tif.pages[index]
        # TiffArray seeks individual row strips. Preload their exact span once, excluding other planes.
        offsets, lengths = page.dataoffsets, page.databytecounts
        first = min(offsets)
        last = max(a + b for a, b in zip(offsets, lengths))
        reader.seek(first)
        raw = reader.read(last - first)
        plane = page.asarray(maxworkers=1)
        receipt = {
            "page": index,
            "z": int(px.get("SizeZ")) // 2,
            "source_width": int(px.get("SizeX")),
            "source_height": int(px.get("SizeY")),
            "native_strips_sha256": sha(raw),
            "native_span": [first, last],
            "channels": [c.get("Name") for c in px.findall("{*}Channel")],
            "xml_sha256": sha(xml.encode()),
        }
    return plane, receipt


def nucleus_instances(payload):
    with tifffile.TiffFile(io.BytesIO(payload)) as tif:
        series = tif.series[0]
        if "C" not in series.axes:
            raise ValueError("Missing native segmentation channel dimension")
        volumes = series.asarray(maxworkers=1)
        nuclei = np.take(volumes, 0, axis=series.axes.index("C"))
        ids = np.unique(nuclei)
        return int(np.count_nonzero(ids > 0))


class Bangkok:
    def __init__(self, source):
        archive = json.loads((source / "figshare_19960232.json").read_text())["files"][
            0
        ]
        self.url, self.size = archive["download_url"], archive["size"]
        self.members = {
            r["path"]: r
            for r in json.loads((source / "thailand_physical_members.json").read_text())
            if r["path"].startswith(
                (
                    "CTC_CCA_dataset/Annotations/",
                    "CTC_CCA_dataset/raw_images_for_model/brightfield/",
                )
            )
        }

    @staticmethod
    def count(annotation):
        return len(ET.fromstring(annotation).findall("object"))


def zipped_member(session, url, size, name, spec):
    fetch = range_access(session, url, size)
    start = spec["local_header"]
    header = fetch(start, start + 29)
    if header[:4] != b"PK\x03\x04":
        raise ValueError("Bad native local ZIP header")
    fn, extra = struct.unpack_from("<HH", header, 26)
    packed = fetch(start + 30, start + 30 + fn + extra + spec["compressed"] - 1)
    if packed[:fn].decode() != name:
        raise ValueError("Native ZIP member mismatch")
    compressed = packed[fn + extra :]
    raw = zlib.decompress(compressed, -15) if spec["method"] == 8 else compressed
    if len(raw) != spec["uncompressed"] or zlib.crc32(raw) != spec["crc32"]:
        raise ValueError("Native ZIP CRC mismatch")
    return raw


def wageningen_roi(image):
    height, width = image.shape[:2]
    return image[
        round(0.05 * height) - 1 : round(0.95 * height),
        round(0.05 * width) - 1 : round(0.95 * width),
    ]


def project(stage, sources, site, workers, limit=None):
    rows = [
        r
        for r in json.loads((stage / "source_roster.json").read_text())
        if r["site"] == site
    ]
    if limit:
        rows = rows[:limit]
    output = stage / "observed" / site
    output.mkdir(parents=True, exist_ok=True)
    if site == "Seattle":
        pairs = {
            r["id"]: r
            for r in json.loads(
                (sources / "allen_paired_physical_objects.json").read_text()
            )
        }
    if site == "Bangkok":
        bangkok = Bangkok(sources)
    if site == "Wageningen":
        archive_spec = next(
            i
            for i in json.loads((sources / "wageningen_zenodo.json").read_text())[
                "files"
            ]
            if "THP1" in i["key"]
        )
        member_specs = {
            i["path"]: i
            for i in json.loads(
                (sources / "wageningen_physical_members.json").read_text()
            )
        }

    def one(row):
        field = row["field"]
        saved = output / (field + ".npz")
        record = output / (field + ".json")
        if saved.exists() and record.exists():
            return
        with requests.Session() as session:
            if site == "Seattle":
                entry = pairs[field]
                raw = entry["raw"]
                url = "https://allencell.s3.amazonaws.com/" + urllib.parse.quote(
                    raw["key"]
                )
                reader = ReadRanges(
                    raw["size"], range_access(session, url, raw["size"], raw["etag"])
                )
                plane, receipt = single_plane(reader)
                if permitted_reference(row):
                    seg = entry["seg"]
                    url = "https://allencell.s3.amazonaws.com/" + urllib.parse.quote(
                        seg["key"]
                    )
                    native = range_access(session, url, seg["size"], seg["etag"])(
                        0, seg["size"] - 1
                    )
                    (output / (field + ".calibration.ome.tif")).write_bytes(native)
                    receipt.update(
                        calibration_count=nucleus_instances(native),
                        reference_sha256=sha(native),
                    )
            elif site == "Bangkok":
                native = zipped_member(
                    session,
                    bangkok.url,
                    bangkok.size,
                    row["image"],
                    bangkok.members[row["image"]],
                )
                plane = tifffile.imread(io.BytesIO(native))
                receipt = {"source_sha256": sha(native)}
                if permitted_reference(row):
                    xml = zipped_member(
                        session,
                        bangkok.url,
                        bangkok.size,
                        row["reference"],
                        bangkok.members[row["reference"]],
                    )
                    (output / (field + ".calibration.xml")).write_bytes(xml)
                    receipt.update(
                        calibration_count=bangkok.count(xml), reference_sha256=sha(xml)
                    )
            else:

                def read_well(name):
                    archive_path = sources / archive_spec["key"]
                    if (
                        archive_path.is_file()
                        and archive_path.stat().st_size == archive_spec["size"]
                    ):
                        with zipfile.ZipFile(archive_path) as archive:
                            return archive.read(name)
                    return zipped_member(
                        session,
                        archive_spec["links"]["self"],
                        archive_spec["size"],
                        name,
                        member_specs[name],
                    )

                native = read_well(row["image"])
                whole = tifffile.imread(io.BytesIO(native))
                plane = wageningen_roi(whole)
                receipt = {
                    "source_sha256": sha(native),
                    "whole_native_shape": list(whole.shape),
                    "crop": "published 5 percent per side, one-based inclusive R bounds",
                }
                if permitted_reference(row):
                    dye = read_well(row["reference"])
                    (output / (field + ".calibration.tif")).write_bytes(dye)
                    receipt.update(reference_sha256=sha(dye))
        if (
            plane.ndim == 3
            and plane.shape[-1] in (3, 4)
            and np.array_equal(plane[:, :, 0], plane[:, :, 1])
            and np.array_equal(plane[:, :, 0], plane[:, :, 2])
        ):
            plane = plane[:, :, 0]
        if plane.ndim != 2:
            raise ValueError(
                f"Native brightfield {site} {field} has unexpected dimensions {plane.shape}"
            )
        payload = io.BytesIO()
        np.savez_compressed(payload, brightfield=plane)
        tmp = saved.with_suffix(".partial")
        tmp.write_bytes(payload.getvalue())
        tmp.replace(saved)
        receipt.update(
            field=field,
            shape=list(plane.shape),
            dtype=str(plane.dtype),
            pixel_sha256=sha(plane.tobytes()),
            role=row["role"],
        )
        record.write_text(json.dumps(receipt, indent=2) + "\n")
        print(site, field, row["role"], flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("sources", type=Path)
    p.add_argument("site", choices=["Seattle", "Bangkok", "Wageningen"])
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    project(a.stage, a.sources, a.site, a.workers, a.limit)
