"""Independently reacquire native image labels and original field counts, or replay a scored loss table."""

import argparse
import csv
import hashlib
import io
import itertools
import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def download(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=45) as stream:
                return stream.read()
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def allen(field, hours, stream=False):
    from numcodecs import blosc

    dataset = "feeding_control" if field.startswith("2023") else "baseline_colonies"
    prefix = f"aics/nuc-morph-dataset/hipsc_fov_nuclei_timelapse_dataset/hipsc_fov_nuclei_timelapse_data_used_for_analysis/{dataset}_fov_timelapse_dataset/{field}/seg.ome.zarr/"
    host = "https://allencell.s3.amazonaws.com/"
    array = json.loads(download(host + prefix + "0/.zarray"))
    clock = json.loads(download(host + prefix + ".zattrs"))["multiscales"][0][
        "datasets"
    ][0]["coordinateTransformations"][0]["scale"][0]
    depth, height, width = array["shape"][2:]
    if array["dtype"] != "<u2" or clock != 5:
        raise ValueError("Unexpected type or frame interval")
    records, previously_seen = [], {}
    for hour in hours:
        location = f"{prefix}0/{round(hour * 60 / clock)}/0/"
        params = urllib.parse.urlencode({"list-type": "2", "prefix": location})
        listing = ET.fromstring(download(host + "?" + params))
        objects = {
            v.findtext("{*}ETag").strip('"'): v.findtext("{*}Key")
            for v in listing.findall("{*}Contents")
        }
        z = {
            int(v.findtext("{*}Key")[len(location) :].split("/")[0])
            for v in listing.findall("{*}Contents")
        }
        if z != set(range(depth)):
            raise ValueError("An original z plane is missing")
        ids = np.zeros(65536, dtype=bool)

        def recover(pair):
            etag, path = pair
            blob = download(host + path)
            if hashlib.md5(blob).hexdigest() != etag:
                raise ValueError("Source slice checksum mismatch")
            decoded = np.frombuffer(blosc.decompress(blob), dtype="<u2")
            if decoded.size != height * width:
                raise ValueError("Wrong number of original labeled pixels")
            occupancy = np.zeros(65536, dtype=bool)
            occupancy[decoded] = True
            return etag, np.flatnonzero(occupancy)

        # Each worker reconstructs a small occupancy set. This bounds RAM and avoids
        # serial request latency when verifying all slices of the original 3D mask.
        missing = [
            (etag, path)
            for etag, path in objects.items()
            if etag not in previously_seen
        ]
        with ThreadPoolExecutor(6) as pool:
            previously_seen.update(pool.map(recover, missing))
        for etag in objects:
            ids[previously_seen[etag]] = True
        ids[0] = False
        records.append(
            ["Seattle", field[:8], "hiPSC", field, "baseline", hour, int(ids.sum())]
        )
        if stream:
            print(json.dumps(records[-1]), flush=True)
        print(field, hour, file=sys.stderr, flush=True)
    return records


def leiden(hours):
    root = "https://raw.githubusercontent.com/lacdr-tox/heldring-E2S-modeling/4b8728bbef3f82439e04730cf77c6962e30124ad/GFP_analysis/data/"
    names = [
        "20200624_Exp266_72hrslive_Summarydata.txt",
        "20200630_Exp268_Nikon2_72hrslive_Summarydata.txt",
        "20200707_Exp272_72hrslive_SummaryData.txt",
    ]
    physical = defaultdict(dict)
    for name in names:
        for record in csv.DictReader(
            io.StringIO(download(root + name).decode()), delimiter="\t"
        ):
            hour = int(record["timeID"]) - 1
            if (
                hour not in hours
                or record["variable"] != "imageCountParentObj"
                or record["treatment"] not in {"medium", "DMSO_T1", "DMSO_T2"}
            ):
                continue
            well, position = record["locationID"].split("_")
            key = (
                "Leiden",
                record["plateID"],
                record["cell_line"],
                well,
                record["treatment"],
                hour,
            )
            if position in physical[key]:
                raise ValueError("Duplicate original physical position")
            physical[key][position] = int(record["value"])
    if any(set(group) != {"1", "2"} for group in physical.values()):
        raise ValueError("Expected image positions 1 and 2")
    return [
        list(key) + [np.mean(list(data.values()))] for key, data in physical.items()
    ]


def read_sources(hours):
    sites = [
        "20200323_05_large",
        "20200323_06_medium",
        "20200323_09_small",
        "20230720_01_control",
    ]
    with ThreadPoolExecutor(2) as pool:
        output = [
            row
            for result in pool.map(lambda field: allen(field, hours), sites)
            for row in result
        ]
    output += leiden(hours)
    return {
        "columns": [
            "site",
            "acquisition",
            "line",
            "physical_group",
            "condition",
            "hour",
            "count",
        ],
        "rows": sorted(output),
    }


PRIMARY = "hourly/adaptive/capacity_plus_calibrated_drift"
KEYS = ["site", "acquisition", "line", "physical_group", "condition", "hour"]


def compare_original(original, published):
    def keyed(rows):
        counts = {}
        for row in rows:
            key = tuple(str(row[col]) for col in KEYS)
            if key in counts:
                raise ValueError(f"Duplicate physical source key {key}")
            counts[key] = float(row["count"])
        return counts

    measured = keyed(
        dict(zip(original["columns"], r, strict=True)) for r in original["rows"]
    )
    official = keyed(published)
    if measured.keys() != official.keys():
        raise ValueError("Physical source rosters differ")
    for key, value in measured.items():
        if value != official[key]:
            raise ValueError(f"Original count mismatch on {key}")
    return {
        "physical_group_hours": len(measured),
        "sites": {
            site: sum(k[0] == site for k in measured)
            for site in sorted({k[0] for k in measured})
        },
        "maximum_count_difference": 0.0,
    }


def replay(packet):
    ids, sites, roles, dates = [
        packet[k].astype(str) for k in ("ids", "site", "role", "date")
    ]
    names = packet["names"].tolist()
    original_methods = np.array(
        [
            i
            for i, n in enumerate(names)
            if not n.startswith(("historical/", "matched/"))
        ]
    )
    all_methods = np.arange(len(names))
    fields = {
        "original": (original_methods, names.index(PRIMARY), 0.05 / (30 * 31 * 2)),
        "full": (all_methods, names.index(PRIMARY), 0.05 / (30 * 31 * 4)),
        "historical": (
            all_methods,
            names.index(str(packet["matched_nominee"].item())),
            0.05 / (30 * 31 * 4),
        ),
    }
    out = {}
    for site, role in (
        ("Seattle", "primary"),
        ("Leiden", "primary"),
        ("Leiden", "vehicle"),
    ):
        where = np.flatnonzero((sites == site) & (roles == role))
        result = {}
        for scale, y, f in (
            ("count", packet["truth"], packet["counts"]),
            (
                "log2",
                np.log2((packet["truth"] + 1) / (packet["current"] + 1)),
                packet["values"],
            ),
        ):
            loss = np.abs(f[:, where] - y[where])
            mean = loss.mean(axis=1)
            blocks = []
            for key in sorted(set(dates[where])):
                active = dates[where] == key
                blocks.append((int(active.sum()), loss[:, active].sum(axis=1)))
            draws = []
            for draw in itertools.product(blocks, repeat=len(blocks)):
                draws.append(sum(stats for _, stats in draw) / sum(n for n, _ in draw))
            draws = np.array(draws)
            by_date = {
                k: loss[:, dates[where] == k].mean(axis=1).tolist()
                for k in sorted(set(dates[where]))
            }
            estimates = {
                "mae": dict(zip(names, mean.tolist(), strict=True)),
                "mae_by_date": by_date,
            }
            for field, (indices, q, tail) in fields.items():
                alternatives = indices[indices != q]
                gains = draws[:, alternatives].min(axis=1) - draws[:, q]
                estimates[field] = {
                    "draws": gains.tolist(),
                    "quantiles": np.quantile(
                        gains, [tail, 0.025, 0.975], method="inverted_cdf"
                    ).tolist(),
                }
            result[scale] = estimates
        out[f"{site}/{role}"] = result
    return {"groups": len(ids), "methods": len(names), "panels": out}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action", choices=("early", "released", "scores", "seattle", "leiden")
    )
    cli.add_argument("--packet")
    cli.add_argument("--field")
    cli.add_argument("--hours", nargs="+", type=int)
    opts = cli.parse_args()
    if opts.action in {"seattle", "leiden"}:
        if not opts.hours or any(h not in [*range(25), 36] for h in opts.hours):
            raise ValueError("Unknown observation clock")
        if opts.action == "seattle":
            allen(opts.field, opts.hours, stream=True)
        else:
            for row in leiden(opts.hours):
                print(json.dumps(row), flush=True)
        sys.exit(0)
    if opts.action == "scores":
        with np.load(opts.packet) as payload:
            output = replay(payload)
    else:
        output = read_sources([36] if opts.action == "released" else list(range(25)))
    print(json.dumps(output, allow_nan=False))
