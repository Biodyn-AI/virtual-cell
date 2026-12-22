"""Project sixteen shape measurements from the public, versioned JUMP plate profiles."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.fs as fs
import pyarrow.parquet as pq

FEATURES = [
    f"{obj}_AreaShape_{name}"
    for obj in ("Cells", "Nuclei")
    for name in (
        "Area",
        "Compactness",
        "Eccentricity",
        "Extent",
        "FormFactor",
        "MajorAxisLength",
        "MinorAxisLength",
        "Solidity",
    )
]


def metadata(root):
    """Retrieve the identical public plate/well roster used to assign all panels."""
    from urllib.request import urlopen

    revision = "016e865fa0691244e0860943e41c7d6a88ed2580"
    root.mkdir(exist_ok=True, parents=True)
    for name in ("plate.csv.gz", "well.csv.gz"):
        dest = root / name
        if not dest.exists():
            url = f"https://raw.githubusercontent.com/jump-cellpainting/datasets/{revision}/metadata/{name}"
            with urlopen(url, timeout=60) as response:
                dest.with_suffix(".partial").write_bytes(response.read())
            dest.with_suffix(".partial").rename(dest)
    (root / "metadata_revision.txt").write_text(revision + "\n")


def selected_plates(root, sources):
    table = pd.read_csv(root / "plate.csv.gz", dtype=str)
    for source in sources:
        rows = table[
            (table.Metadata_Source == f"source_{source}")
            & (table.Metadata_PlateType == "TARGET2")
        ]
        plates = rows.sort_values(["Metadata_Batch", "Metadata_Plate"]).drop_duplicates(
            "Metadata_Batch"
        )
        for idx in np.rint(np.linspace(0, len(plates) - 1, min(6, len(plates)))).astype(
            int
        ):
            yield plates.iloc[idx].to_dict()


def fetch(root, sources, plates=None, manifest=None):
    store = fs.S3FileSystem(
        anonymous=True, region="us-east-1", connect_timeout=10, request_timeout=40
    )

    def one(row):
        site, batch, plate = (
            row["Metadata_" + v] for v in ("Source", "Batch", "Plate")
        )
        key = f"cellpainting-gallery/cpg0016-jump/{site}/workspace/profiles/{batch}/{plate}/{plate}.parquet"
        dest = root / (site + "__" + plate + ".parquet")
        if not dest.exists():
            table = pq.read_table(
                key,
                filesystem=store,
                columns=[
                    "Metadata_Source",
                    "Metadata_Plate",
                    "Metadata_Well",
                    *FEATURES,
                ],
            )
            pq.write_table(
                table.replace_schema_metadata(None), dest.with_suffix(".partial")
            )
            dest.with_suffix(".partial").rename(dest)
        return dict(
            key=key,
            projection=dest.name,
            size=store.get_file_info(key).size,
            sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
            **row,
        )

    with ThreadPoolExecutor(5) as pool:
        rows = list(
            pool.map(one, selected_plates(root, sources) if plates is None else plates)
        )
    (
        root / (manifest or ("profiles_" + "_".join(map(str, sources)) + ".json"))
    ).write_text(json.dumps(rows, indent=2) + "\n")
    print(
        "Projected profiles",
        len(rows),
        sum((root / r["projection"]).stat().st_size for r in rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("sites", nargs="+", type=int)
    a = p.parse_args()
    metadata(a.source)
    fetch(a.source, a.sites)
