"""Audit the two deposited CellProfiler nuclear references on blinded fluorescence crops."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from repeat_label_free_count_issue import digest, protected_json
from repeat_label_free_count_jump_projection import fetch, integer

SIZE = 224
CONTEXT = 16


def order(value):
    return hashlib.sha256(("f54/reference/" + value).encode()).digest()


def make_panels(stage):
    roster = stage / "source_roster.json"
    if (
        digest(roster)
        != json.loads((stage / "registration.json").read_text())["source_roster_sha256"]
    ):
        raise ValueError("Frozen cohort differs")
    rows = json.loads(roster.read_text())
    root = stage / "reference_audit"
    root.mkdir(exist_ok=True)
    enrolled = []
    for site in [5, 10]:
        records = [r for r in rows if r["site"] == site and r["role"] == "calibration"]
        # Represent all four independent calibration dates before sampling a second field.
        dates = sorted({r["group"] for r in records}, key=order)
        groups = [
            sorted(
                [r for r in records if r["group"] == g], key=lambda r: order(r["id"])
            )
            for g in dates
        ]
        fields = [
            r for idx in range(6) for fields in groups for r in fields[idx : idx + 1]
        ][:6]
        for field in fields:
            physical = stage / "physical" / field["id"]
            original = fetch(physical, field["dna"], "calibration_dna.tif")
            with Image.open(io.BytesIO(original)) as img:
                w, h = img.size
            for index in range(2):
                k = f"{field['id']}/{index}"
                hsh = order(k)
                # The two crops are disjoint and stay clear of original field edges.
                left = (
                    CONTEXT
                    + index * (w // 2)
                    + int.from_bytes(hsh[:4], "big") % (w // 2 - SIZE - 2 * CONTEXT)
                )
                top = CONTEXT + int.from_bytes(hsh[4:8], "big") % (
                    h - SIZE - 2 * CONTEXT
                )
                enrolled.append(
                    {
                        "field": field["id"],
                        "site": site,
                        "group": field["group"],
                        "plot": hsh.hex(),
                        "left": left,
                        "top": top,
                        "source_sha256": hashlib.sha256(original).hexdigest(),
                    }
                )
    ordered = sorted(enrolled, key=lambda x: x["plot"])
    for k, e in enumerate(ordered, 1):
        e["label"] = k
    protected_json(root / "registered_patches.json", ordered)
    side = SIZE + 2 * CONTEXT
    for start in range(0, len(ordered), 6):
        sheet = Image.new("RGB", (3 * (side + 8), 2 * (side + 30)), (20, 20, 20))
        for idx, e in enumerate(ordered[start : start + 6]):
            original = stage / "physical" / e["field"] / "calibration_dna.tif"
            with Image.open(original) as image:
                x, y = e["left"], e["top"]
                view = np.asarray(
                    image.crop(
                        (
                            x - CONTEXT,
                            y - CONTEXT,
                            x + SIZE + CONTEXT,
                            y + SIZE + CONTEXT,
                        )
                    ),
                    dtype=float,
                )
            low, high = np.percentile(view, [1, 99.5])
            tile = Image.fromarray(
                np.uint8(255 * np.clip((view - low) / max(1.0, high - low), 0, 1))
            ).convert("RGB")
            ImageDraw.Draw(tile).rectangle(
                (CONTEXT - 1, CONTEXT - 1, CONTEXT + SIZE, CONTEXT + SIZE),
                outline=(30, 160, 255),
                width=1,
            )
            px, py = (idx % 3) * (side + 8), (idx // 3) * (side + 30)
            sheet.paste(tile, (px, py + 20))
            ImageDraw.Draw(sheet).text((px + 3, py + 2), str(e["label"]), fill="white")
        sheet.save(root / f"blind_{start // 6 + 1}.png")
    protected_json(
        root / "rules.json",
        {
            "count": "Visible nuclear centers within the blue frame; exclude apparent debris. Include center on left/top, exclude on right/bottom. Report uncertainty or overlapping/saturated regions.",
            "source_roster_sha256": digest(roster),
            "patch_sha256": digest(root / "registered_patches.json"),
        },
    )


def compare(stage):
    root = stage / "reference_audit"
    rows = json.loads((root / "registered_patches.json").read_text())
    observer = json.loads((root / "observer.json").read_text())
    if set(observer["counts"]) != {str(r["label"]) for r in rows}:
        raise ValueError("All blind calls required")
    paired = []
    for r in rows:
        unit = stage / "physical" / r["field"]
        measurement = json.loads((unit / "calibration_source.json").read_text())
        objects = unit / "calibration_nuclei.csv.gz"
        with gzip.open(objects, "rt", encoding="utf-8-sig", newline="") as f:
            table = csv.DictReader(f)
            coords = next(
                (
                    (x, y)
                    for x, y in [
                        ("AreaShape_Center_X", "AreaShape_Center_Y"),
                        ("Location_Center_X", "Location_Center_Y"),
                        ("Nuclei_Location_Center_X", "Nuclei_Location_Center_Y"),
                    ]
                    if x in table.fieldnames and y in table.fieldnames
                ),
                None,
            )
            if coords is None:
                raise ValueError("Source nuclear centroids unavailable")
            total = within = 0
            for item in table:
                if integer(item["ImageNumber"]) != measurement["image_number"]:
                    continue
                total += 1
                x, y = map(float, (item[coords[0]], item[coords[1]]))
                within += (
                    r["left"] <= x < r["left"] + SIZE
                    and r["top"] <= y < r["top"] + SIZE
                )
        if total != measurement["count"]:
            raise ValueError("Source total differs")
        paired.append(
            {
                "label": r["label"],
                "site": r["site"],
                "field": r["field"],
                "source": within,
                "observer": observer["counts"][str(r["label"])],
            }
        )
    summary = {}
    for site in (5, 10):
        sub = [v for v in paired if v["site"] == site]
        delta = np.array([v["source"] - v["observer"] for v in sub])
        summary[str(site)] = {
            "patches": len(sub),
            "fields": len({v["field"] for v in sub}),
            "mae": float(np.abs(delta).mean()),
            "bias": float(delta.mean()),
            "max_absolute_gap": int(np.abs(delta).max()),
        }
    protected_json(
        root / "comparison.json",
        {
            "observer_sha256": digest(root / "observer.json"),
            "patch_sha256": digest(root / "registered_patches.json"),
            "summary": summary,
            "physical": paired,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("action", choices=["panels", "compare"])
    a = p.parse_args()
    make_panels(a.stage) if a.action == "panels" else compare(a.stage)
