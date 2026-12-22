"""Read selected scheduled planes from the original LMU nuclear TIFFs without decoding any other clock."""

import argparse
import base64
import hashlib
import json
import re
import struct
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor


def published_fields(urls):
    fields = []
    pattern = re.compile(
        r"/(data_set_4_ctrl_10min|data_set_7_untreated_10min)/(\d{6})_[^/]+_XY(\d+)_nucleus\.tif$"
    )
    for url in urls:
        match = pattern.search(url)
        if match:
            dataset, stamp, field = match.groups()
            fields.append(
                {
                    "date": "20" + stamp,
                    "field": "XY" + field,
                    "role": (
                        "primary" if dataset.startswith("data_set_4") else "untreated"
                    ),
                    "url": url.replace("physik.lmu.de", "physik.uni-muenchen.de"),
                }
            )
    keys = [(f["date"], f["field"]) for f in fields]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicated LMU field")
    return sorted(fields, key=lambda x: (x["date"], x["field"]))


def packed_image(tags, directory, origin):
    def values(tag):
        kind, count, value = tags[tag]
        if count == 1:
            return [value]
        if kind != 4:
            raise ValueError("Expected 32-bit original strip index")
        return list(struct.unpack_from(f"<{count}I", directory, value - origin))

    width, height = values(256)[0], values(257)[0]
    if values(258) != [8] or values(259) != [1] or values(277) != [1]:
        raise ValueError("Unsupported original TIFF pixel type")
    starts, sizes = values(273), values(279)
    if (
        len(starts) != len(sizes)
        or sum(sizes) != width * height
        or any(
            b != a + n
            for a, b, n in zip(starts[:-1], starts[1:], sizes[:-1], strict=True)
        )
    ):
        raise ValueError("Native nuclear image strips must be contiguous")
    return width, height, starts[0], starts[-1] + sizes[-1]


def portion(url, first, n):
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={first}-{first+n-1}"}
            )
            with urllib.request.urlopen(req, timeout=70) as stream:
                interval = stream.headers.get("Content-Range", "")
                if stream.status != 206 or not interval.startswith(
                    f"bytes {first}-{first+n-1}/"
                ):
                    raise ValueError(
                        "Original server did not honor requested native byte interval"
                    )
                raw = stream.read(n)
                if len(raw) != n:
                    raise OSError("Truncated native HTTP response")
            return raw, int(interval.split("/")[-1])
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def read_ifd(url, pos):
    entries = struct.unpack("<H", portion(url, pos, 2)[0])[0]
    if not 8 <= entries <= 48:
        raise ValueError("Unknown native TIFF directory")
    data = portion(url, pos + 2, 12 * entries + 4)[0]
    tags = {}
    for i in range(entries):
        tag, kind, n, value = struct.unpack_from("<HHII", data, 12 * i)
        tags[tag] = (kind, n, value if kind != 3 or n != 1 else value & 65535)
    return tags, struct.unpack_from("<I", data, 12 * entries)[0]


def original_clocks(item, hours):
    prefix, size = portion(item["url"], 0, 8)
    if prefix[:4] != b"II*\0":
        raise ValueError("Unknown original byte order")
    first = struct.unpack_from("<I", prefix, 4)[0]
    _, second = read_ifd(item["url"], first)
    step = second - first
    if step <= 0:
        raise ValueError("Short original TIFF acquisition")
    # These exported TIFFs have a constant-size uncompressed image directory/plane layout.
    # Check the directory link and stripe boundaries at every measured clock.
    out = []
    for hour in hours:
        position = first + 6 * hour * step
        if position + 2 >= size:
            out.append(
                {"hour": hour, "covered": False, "reason": "original stack too short"}
            )
            continue
        tags, successor = read_ifd(item["url"], position)
        if successor not in (0, position + step):
            raise ValueError("Unexpected change in original TIFF directory layout")
        lower = min(tags[k][2] for k in (273, 279))
        upper = max(tags[k][2] + tags[k][1] * 4 for k in (273, 279))
        strip_tables, _ = portion(item["url"], lower, upper - lower)
        width, height, first_pixel, end = packed_image(tags, strip_tables, lower)
        if end != position:
            raise ValueError("Original pixel plane does not end at its directory")
        status = {
            "hour": hour,
            "covered": True,
            "size": size,
            "width": width,
            "height": height,
            "first_pixel": first_pixel,
            "end": end,
        }
        if hour != 36:
            raw, _ = portion(item["url"], first_pixel, end - first_pixel)
            status["sha256"] = hashlib.sha256(raw).hexdigest()
            status["plane_zlib"] = base64.b64encode(zlib.compress(raw, 4)).decode()
        out.append(status)
    return {**item, "clocks": out}


def save(folder, record):
    path = folder / "fields" / (record["date"] + "_" + record["field"])
    path.mkdir(parents=True, exist_ok=True)
    for clock in record["clocks"]:
        if "plane_zlib" in clock:
            blob = base64.b64decode(clock.pop("plane_zlib"))
            if hashlib.sha256(zlib.decompress(blob)).hexdigest() != clock["sha256"]:
                raise ValueError("Corrupt native image transfer")
            (path / f'hour_{clock["hour"]:02d}.zlib').write_bytes(blob)
    (path / "early_source.json").write_text(json.dumps(record, indent=2) + "\n")


def work(args):
    with ThreadPoolExecutor(args.workers) as pool:
        for record in pool.map(
            lambda x: original_clocks(x, [0, 12, 24, 36]),
            json.load(sys.stdin),
            chunksize=1,
        ):
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=3)
    opts = cli.parse_args()
    work(opts)
