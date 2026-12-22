"""Enroll brightfield images using archive names and physical acquisition identifiers only."""

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path


def order(key, values):
    return sorted(
        values, key=lambda value: hashlib.sha256(f"f47/{key}/{value}".encode()).digest()
    )


def seattle_rows(pairs, ncal=8, nheld=24):
    dates = collections.defaultdict(lambda: collections.defaultdict(dict))
    for item in pairs:
        if item["date"] not in {"20200323", "20230720"}:
            dates[item["date"]][item["plate"]][item["id"]] = item
    rows, selected_plates = [], set()
    for day in order("date", dates):
        plates = [
            p
            for p, fields in dates[day].items()
            if len(fields) >= 3 and p not in selected_plates
        ]
        if not plates:
            continue
        plate = order("plate", plates)[0]
        role = "calibration" if len(selected_plates) < ncal else "held"
        selected_plates.add(plate)
        for field in order("field", dates[day][plate])[:3]:
            record = dates[day][plate][field]
            rows.append(
                {
                    "field": field,
                    "group": day,
                    "plate": plate,
                    "site": "Seattle",
                    "role": role,
                    "image": record["raw"]["key"],
                    "reference": record["seg"]["key"],
                }
            )
        if len(selected_plates) == ncal + nheld:
            return rows
    raise ValueError("Insufficient unique dates and plates")


def bangkok_rows(members, ncal=8):
    roots = {
        "image": "raw_images_for_model/brightfield",
        "cal": "Annotations/trainval",
        "reference": "Annotations/test/Unioned",
        "reader1": "Annotations/test/Expert1",
        "reader2": "Annotations/test/Expert2",
    }
    fields = {k: {} for k in roots}
    for member in members:
        name = Path(member["path"])
        if name.suffix not in {".tiff", ".xml"}:
            continue
        for kind, root in roots.items():
            if str(name.parent) == "CTC_CCA_dataset/" + root:
                fields[kind][name.stem] = str(name)
    held = set(fields["reference"])
    if held != fields["reader1"].keys() or held != fields["reader2"].keys():
        raise ValueError("Native reader field sets differ")
    cal = set(fields["cal"])
    if held & cal or (held | cal) != fields["image"].keys():
        raise ValueError("Invalid native annotation split")
    group = {f: re.fullmatch(r"(r\d+c\d+)f\d+p\d+", f).group(1) for f in held | cal}
    rows = []
    for well in sorted(set(group.values())):
        calibrators = order("field", [f for f in cal if group[f] == well])[:ncal]
        if len(calibrators) != ncal:
            raise ValueError(f"Too few calibrators in {well}")
        for f in calibrators + sorted(f for f in held if group[f] == well):
            role = "held" if f in held else "calibration"
            row = {
                "field": f,
                "group": well,
                "plate": "",
                "site": "Bangkok",
                "role": role,
                "image": fields["image"][f],
                "reference": fields["reference" if f in held else "cal"][f],
            }
            if f in held:
                row.update(reader1=fields["reader1"][f], reader2=fields["reader2"][f])
            rows.append(row)
    return rows


def wageningen_rows(members, ncal=24):
    channels = {"BF": {}, "DAPI": {}}
    for member in members:
        match = re.fullmatch(
            r"20231116_1300_mm_([A-H]\d+)_EXP1_(BF|DAPI)\.tif", member["path"]
        )
        if match:
            well, channel = match.groups()
            channels[channel][well] = member["path"]
    if channels["BF"].keys() != channels["DAPI"].keys():
        raise ValueError("Native brightfield/DAPI well mismatch")
    return [
        {
            "site": "Wageningen",
            "group": "20231116",
            "plate": "EXP1",
            "field": well,
            "role": "calibration" if i < ncal else "held",
            "image": channels["BF"][well],
            "reference": channels["DAPI"][well],
        }
        for i, well in enumerate(order("field", channels["BF"]))
    ]


def register(sources, output):
    def read(name):
        return json.loads((sources / name).read_text())

    rows = (
        seattle_rows(read("allen_paired_physical_objects.json"))
        + bangkok_rows(read("thailand_physical_members.json"))
        + wageningen_rows(read("wageningen_physical_members.json"))
    )
    expected = {"Seattle": (24, 72), "Bangkok": (24, 120), "Wageningen": (24, 72)}
    for site, (cal, held) in expected.items():
        roles = collections.Counter(r["role"] for r in rows if r["site"] == site)
        if roles != {"calibration": cal, "held": held}:
            raise ValueError((site, roles))
    output.mkdir(parents=True, exist_ok=True)
    roster = output / "source_roster.json"
    content = json.dumps(rows, indent=2) + "\n"
    if roster.exists() and roster.read_text() != content:
        raise ValueError("Conflicting existing roster")
    roster.write_text(content)
    receipt = {
        "source_roster_sha256": hashlib.sha256(content.encode()).hexdigest(),
        "counts": {s: {"calibration": a, "held": b} for s, (a, b) in expected.items()},
    }
    (output / "registration.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    register(args.sources, args.output)
