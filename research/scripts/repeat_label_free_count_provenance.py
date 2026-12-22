"""Bind every masked imaging observation, permitted source count and historical image dependency."""

import argparse
import json
from pathlib import Path

from repeat_label_free_count_issue import digest, protected_json


def validate_physical(row, observed):
    if (
        row["role"] != observed["role"]
        or row["field"] != observed["field"]
        or len(observed["pixel_sha256"]) != 64
    ):
        raise ValueError("Masked source identity or role differs")
    if (
        row["role"] == "held"
        and {"calibration_count", "reference_sha256", "count", "reader1", "reader2"}
        & observed.keys()
    ):
        raise ValueError("Target reference is present in the prediction interface")


def bind(stage, sources):
    metadata = {}
    historical = {}
    archive = {}
    for r in json.loads((stage / "source_roster.json").read_text()):
        ident = r["site"] + "/" + r["field"]
        root = stage / "observed" / r["site"]
        p = root / (r["field"] + ".json")
        ref = json.loads(p.read_text())
        validate_physical(r, ref)
        entry = {
            "projection_sha256": digest(p),
            "pixels": ref["pixel_sha256"],
            "source_record": r["role"],
        }
        if r["role"] == "calibration":
            suffix = {
                "Seattle": ".calibration.ome.tif",
                "Bangkok": ".calibration.xml",
                "Wageningen": ".calibration.tif",
            }[r["site"]]
            original = root / (r["field"] + suffix)
            if digest(original) != ref["reference_sha256"]:
                raise ValueError("Permitted reference bytes differ")
            entry["calibration_sha256"] = ref["reference_sha256"]
            if r["site"] == "Wageningen":
                entry["native_calibration_count_sha256"] = digest(
                    stage / "calibration_wageningen" / (r["field"] + ".json")
                )
        metadata[ident] = entry
    for r in json.loads((stage / "history/roster.json").read_text()):
        p = stage / "history" / r["field"]
        historical[r["field"]] = {
            "site": r["site"],
            "physical_unit": r["group"],
            "count": r["count"],
            "masked_plane_archive": digest(Path(str(p) + ".npz")),
            "image_features_sha256": digest(Path(str(p) + ".json")),
        }
    for filename in ["CTC_CCA_dataset.zip", "20231116_1300_mm_THP1.zip"]:
        rec = json.loads((sources / (filename + ".publisher_digest.json")).read_text())
        archive[filename] = rec
        if (sources / filename).stat().st_size != rec["bytes"]:
            raise ValueError("Published physical archive size differs")
    protected_json(
        stage / "masked_source_provenance.json",
        {
            "historic_roster_sha256": digest(stage / "history/roster.json"),
            "registry_sha256": digest(stage / "source_roster.json"),
            "receiving": metadata,
            "historical": historical,
            "publisher_archives": archive,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    p.add_argument("sources", type=Path)
    a = p.parse_args()
    bind(a.stage, a.sources)
