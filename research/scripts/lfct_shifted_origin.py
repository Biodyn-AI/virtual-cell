"""Build a blind first-day count/lineage interface from the observed second frame of well A1."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from lfct_fields import TARGET, shift_origin, xml_view
from lineage_clock import load, save


def build(raw, clock_path):
    meta = json.loads(gzip.decompress(clock_path.read_bytes()))["FLD_102"]
    records = meta["clocks"]
    if ([r["xml_index"] for r in records] != [1, 97, 193] or meta["well"] != "A1" or
            any(abs(r["hours"] - ratio) > .05 for r, ratio in zip(records, (0, 24, 48)))):
        raise ValueError("A1 shifted microscope timestamps not validated")
    source = raw / "MCF10A__20__Annotation__FLD_102.xml.gz"
    manifest = json.loads((raw.parent / "receipts/annotations.json").read_text())
    source_sha = hashlib.sha256(gzip.decompress(source.read_bytes())).hexdigest()
    if source_sha != manifest["MCF10A/20/Annotation/FLD_102.xml"]["sha256"]:
        raise ValueError("Original A1 XML changed")
    view = shift_origin(xml_view(source, 15., 24.25), 1)
    if min(view["counts"]) < 1 or len(view["counts"]) != 97:
        raise ValueError("A1 does not meet shifted-prefix enrollment")
    sx, sy = meta["width_um"] / view["width"], meta["height_um"] / view["height"]
    for spot in view["spots"]:
        spot[2], spot[3] = round(spot[2]*sx, 6), round(spot[3]*sy, 6)
    fields = {"FLD_102": {**view, "source_sha256": source_sha, "magnification": 20,
                          "group_id": "_".join([meta["start_date"], str(meta["plate"]), meta["well"]]),
                          "group_evidence": "Acquisition date, physical plate and well", "condition": "standard imaging",
                          "acquisition": meta, "width": meta["width_um"], "height": meta["height_um"],
                          "area": meta["width_um"]*meta["height_um"], "space_unit": "um"}}
    return {"schema": 1, "clock": "shifted microscope origin", "target_hours": TARGET, "cutoff": 24.,
            "clock_sha256": hashlib.sha256(clock_path.read_bytes()).hexdigest(), "fields": fields}


def aligned_donors(raw, prefix, donor_prefix):
    """Apply the registered median to six donor windows with the identical native-frame shift."""
    trained = load(donor_prefix)
    receiver = load(prefix)["fields"]["FLD_102"]
    ratios = {}
    aligned_indices = [1 + round(h*4) for h in TARGET]
    for field, meta in trained["fields"].items():
        if field == "FLD_102" or meta["magnification"] != 20 or meta["minutes_per_frame"] != 15:
            raise ValueError("Wrong enrollment for shifted peer comparator")
        src = raw / f"MCF10A__20__Annotation__{field}.xml.gz"
        if hashlib.sha256(gzip.decompress(src.read_bytes())).hexdigest() != meta["source_sha256"]:
            raise ValueError("Changed donor XML")
        counts = np.asarray(xml_view(src, 15., 48.25)["counts"])
        ratios[field] = (counts[aligned_indices] / counts[97]).tolist()
    if len(ratios) != 6:
        raise ValueError("Expected six previously scored donors")
    pred = receiver["counts"][-1] * np.median(list(ratios.values()), axis=0)
    return {"status": "prespecified alignment computed after opening A1", "donor_ratios": ratios, "target_hours": TARGET,
            "prefix_sha256": hashlib.sha256(prefix.read_bytes()).hexdigest(),
            "fields": {"FLD_102": {"predictions": {"native_frame_aligned_median_ratio": pred.tolist()}}}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "clock", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--aligned-donors", type=Path, help="Six-well prefix; second positional input then denotes the A1 prefix")
    args = parser.parse_args()
    payload = aligned_donors(args.raw, args.clock, args.aligned_donors) if args.aligned_donors else build(args.raw, args.clock)
    save(args.output, payload)
    print(hashlib.sha256(args.output.read_bytes()).hexdigest())
