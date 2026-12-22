"""Extract a strictly truncated LFCT measurement view and count adjacent-frame events."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
from xml.etree import ElementTree

import numpy as np

from lineage_clock import save

TARGET = [30, 36, 42, 48]


def xml_view(path, minutes, cutoff):
    last = round(cutoff * 60 / minutes)
    if abs(last * minutes / 60 - cutoff) > 1.e-8:
        raise ValueError("Endpoint falls between frames")
    spots, links, declared = {}, set(), set()
    hidden = 0
    metadata = None
    spatial = None
    with gzip.open(path) as stream:
        for _, node in ElementTree.iterparse(stream, events=("end",)):
            if node.tag == "Spot":
                frame = int(node.get("FRAME"))
                # Do not parse xy, visibility, ID or numerical labels above cutoff.
                if frame <= last:
                    i = int(node.get("ID"))
                    if i in spots:
                        raise ValueError("Repeated spot identifier")
                    spots[i] = [frame, i, float(node.get("POSITION_X")), float(node.get("POSITION_Y"))]
                    hidden += int(node.get("VISIBILITY", "1") == "0")
            elif node.tag == "SpotsInFrame":
                declared.add(int(node.get("frame")))
            elif node.tag == "Edge":
                a, b = (int(node.get(k)) for k in ("SPOT_SOURCE_ID", "SPOT_TARGET_ID"))
                if a in spots and b in spots:
                    af, bf = spots[a][0], spots[b][0]
                    if af == bf:
                        raise ValueError("Edge joins two simultaneous observations")
                    links.add((a, b) if af < bf else (b, a))
            elif node.tag == "ImageData":
                metadata = dict(node.attrib)
            elif node.tag == "Model":
                spatial = node.get("spatialunits")
            node.clear()
    if not metadata or int(metadata["nframes"]) <= last or not set(range(last + 1)) <= declared:
        raise ValueError(f"No complete declared coverage through frame {last}: {path.name}")
    ordered = sorted(spots.values())
    counts = Counter(row[0] for row in ordered)
    width = float(metadata["width"]) * float(metadata["pixelwidth"])
    height = float(metadata["height"]) * float(metadata["pixelheight"])
    return {"hours": [i * minutes / 60 for i in range(last + 1)], "counts": [counts[i] for i in range(last + 1)],
            "spots": ordered, "edges": sorted(map(list, links)), "width": width, "height": height,
            "area": width * height, "space_unit": spatial, "hidden_spots_in_view": hidden,
            "nframes_recorded": int(metadata["nframes"]), "minutes_per_frame": minutes}


def shift_origin(view, first):
    """Return a new view starting at a recorded native frame, retaining only internal links."""
    if first == 0:
        return view
    spots = [[f-first, i, x, y] for f, i, x, y in view["spots"] if f >= first]
    retained = {r[1] for r in spots}
    start = view["hours"][first]
    return {**view, "hours": [t - start for t in view["hours"][first:]], "counts": view["counts"][first:],
            "spots": spots, "edges": [[a,b] for a,b in view["edges"] if a in retained and b in retained],
            "frame_offset": first}


def transitions(view):
    # Only one-to-one continuations and one-parent/two-child divisions in the
    # immediately following frame resolve a track. Joint or gap links remain
    # boundary arrivals/losses so that the count identity holds exactly.
    frame = {i: f for f, i, *_ in view["spots"]}
    outgoing, nparents = defaultdict(list), Counter()
    for a, b in view["edges"]:
        if frame[b] == frame[a] + 1:
            outgoing[a].append(b)
            nparents[b] += 1
    counts = np.asarray(view["counts"])
    continuing, divisions = np.zeros(len(counts) - 1, int), np.zeros(len(counts) - 1, int)
    for a, children in outgoing.items():
        if all(nparents[b] == 1 for b in children):
            if len(children) == 1:
                continuing[frame[a]] += 1
            if len(children) == 2:
                divisions[frame[a]] += 1
    arrivals = counts[1:] - continuing - 2 * divisions
    exits = counts[:-1] - continuing - divisions
    if (arrivals < 0).any() or (exits < 0).any() or not np.array_equal(np.diff(counts), divisions + arrivals - exits):
        raise ValueError("Invalid spot and edge census")
    return {"division": divisions.tolist(), "arrivals": arrivals.tolist(), "ends": exits.tolist()}


def physical_clock(source):
    records = source["clocks"]
    if len(records) != 3 or [round(v["hours"]) for v in records] != [0, 24, 48]:
        raise ValueError("Acquisition timestamps do not cover the required clocks")
    step = 24 * 60 / records[1]["xml_index"]
    if step not in (10., 15.) or any(abs(v["xml_index"] * step / 60 - v["hours"]) > .05 for v in records):
        raise ValueError("Acquisition cadence cannot be validated within three minutes")
    return step


def build(raw, clock_path, magnification, assumed_minutes=None):
    if assumed_minutes and (magnification != 10 or assumed_minutes not in (10, 15)):
        raise ValueError("Cadence sensitivity is restricted to the high-light cohort")
    manifest = json.loads((raw.parent / "receipts/annotations.json").read_text())
    clocks = json.loads(gzip.decompress(clock_path.read_bytes()))
    fields, excluded = {}, {}
    for _, entry in sorted(manifest.items()):
        match = re.fullmatch(r"MCF10A__(10|20)__Annotation__(FLD_\d+)\.xml\.gz", entry["path"])
        mag, field = int(match[1]), match[2]
        if mag != magnification:
            continue
        source = raw / entry["path"]
        if hashlib.sha256(gzip.decompress(source.read_bytes())).hexdigest() != entry["sha256"]:
            raise ValueError("Deposited XML checksum mismatch")
        meta = clocks.get(field, {})
        if assumed_minutes:
            minutes = float(assumed_minutes)
        elif not meta or "error" in meta:
            excluded[field] = {"reason": "Missing field-level acquisition metadata"}
            continue
        else:
            minutes = physical_clock(meta)
        view = xml_view(source, minutes, 24.)
        if not assumed_minutes and (meta["magnification"] != mag or view["nframes_recorded"] != meta["n_frames"]):
            raise ValueError("Microscope and annotation identifiers disagree")
        holes = [i for i, n in enumerate(view["counts"]) if n == 0]
        if holes:
            excluded[field] = {"reason": "Empty first-day frames", "empty_frames": holes}
            continue
        if assumed_minutes:
            # All stress fields form one unverified group for well exclusion.
            # Spatial coordinates remain in native pixels until a physical
            # calibration is available for this distinct acquisition.
            fields[field] = {**view, "source_sha256": entry["sha256"], "magnification": mag,
                             "condition": "high-light imaging", "group_id": "unverified_high_light",
                             "group_evidence": "Physical well identity unavailable",
                             "acquisition": {"cadence_assumed_minutes": minutes}}
            continue
        # Map native image-pixel coordinate systems to the microscope field's
        # physical size. Local coordinates remain relative to the same FOV.
        sx, sy = meta["width_um"] / view["width"], meta["height_um"] / view["height"]
        for spot in view["spots"]:
            spot[2] = round(spot[2] * sx, 6)
            spot[3] = round(spot[3] * sy, 6)
        view.update(width=meta["width_um"], height=meta["height_um"],
                    area=meta["width_um"] * meta["height_um"], space_unit="um")
        fields[field] = {**view, "source_sha256": entry["sha256"], "magnification": mag,
                         "condition": "standard imaging" if mag == 20 else "high-light imaging",
                         "group_id": "_".join([meta["start_date"], str(meta["plate"]), meta["well"]]),
                         "group_evidence": "BioTek acquisition date, plate name, physical well",
                         "acquisition": meta}
    if len(fields) + len(excluded) != 9 or not fields:
        raise ValueError("Incomplete LFCT field inventory")
    return {"schema": 1, "clock": f"assumed {assumed_minutes} minutes/frame" if assumed_minutes else "field-specific BioTek metadata", "cutoff": 24.,
            "clock_sha256": hashlib.sha256(clock_path.read_bytes()).hexdigest(),
            "target_hours": TARGET, "fields": fields, "excluded": excluded}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "clock", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--magnification", type=int, required=True, choices=(10, 20))
    parser.add_argument("--assumed-minutes", type=int, choices=(10,15))
    args = parser.parse_args()
    # This entry point always releases a prefix, even with complete XML inputs.
    save(args.output, build(args.raw, args.clock, args.magnification, args.assumed_minutes))
    print(hashlib.sha256(args.output.read_bytes()).hexdigest())
