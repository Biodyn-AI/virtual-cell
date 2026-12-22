"""Cache only the original parquet chunks needed for the prospective shape panel."""

import argparse
import hashlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests
from repeat_painting_fetch import FEATURES

SOURCES = {
    41: (
        "10894238",
        "hcs_cellpainting_eubopen(1).parquet",
        "meta_id_plate",
        "meta_id_well",
    ),
    42: ("17067683", "cellprofiler_raw.parquet", "Metadata_Plate", "Metadata_Well"),
}
SERVIER_ANNOTATIONS = [
    "meta_id_plate",
    "meta_id_well",
    "meta_id_perturbator",
    "meta_concentration",
    "meta_concentration_unit",
    "meta_perturbator_type",
    "meta_control_type",
    "meta_smiles",
    "meta_id_batch",
]


def crosswalks(root):
    folder = root / "new_study_metadata"
    folder.mkdir(exist_ok=True)
    records = [
        (
            "axiom_metadata.parquet",
            "https://zenodo.org/api/records/17067683/files/metadata.parquet/content",
            "92c2a3c4d305d5a8c17efe467ceb1cde6a6c5505e51d395f1d0300882277f8ff",
        ),
        (
            "oasis_compound_list.csv",
            "https://oasisconsortium.org/wp-content/uploads/2024/09/v5_oasis_03Sept2024_simple.csv",
            "38ab73d806e9b51a00a0d3992cc71f6690a9a2b7fa742b89d8b617d245938437",
        ),
    ]
    for name, url, checksum in records:
        path = folder / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == checksum:
            continue
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != checksum:
            raise ValueError(f"OASIS registry object changed: {name}")
        path.with_suffix(".partial").write_bytes(response.content)
        path.with_suffix(".partial").replace(path)


def fetch(root, site):
    if site == 42:
        crosswalks(root)
    record, filename, plate, well = SOURCES[site]
    folder = root / "historical_external/source"
    folder.mkdir(parents=True, exist_ok=True)
    metadata = requests.get(f"https://zenodo.org/api/records/{record}", timeout=40)
    metadata.raise_for_status()
    manifest = next(f for f in metadata.json()["files"] if f["key"] == filename)
    url, size = manifest["links"]["self"], manifest["size"]

    def chunk(span):
        start, stop = span
        for attempt in range(5):
            try:
                response = requests.get(
                    url + "?extent=" + str(start),
                    headers={"Range": f"bytes={start}-{stop}"},
                    timeout=(15, 75),
                )
                response.raise_for_status()
                if (
                    response.status_code != 206
                    or response.headers.get("Content-Range")
                    != f"bytes {start}-{stop}/{size}"
                    or len(response.content) != stop - start + 1
                ):
                    raise ValueError(f"Incorrect source range at {start}")
                return response.content
            except (requests.RequestException, ValueError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)

    end = chunk((size - 8, size - 1))
    start = size - 8 - int.from_bytes(end[:4], "little")
    footer = chunk((start, size - 9)) + end
    schema = pq.ParquetFile(io.BytesIO(b"PAR1" + footer))
    fields = (
        [plate, well, *FEATURES]
        if site == 42
        else [*SERVIER_ANNOTATIONS, *(f.lower() for f in FEATURES)]
    )
    spans = {}
    for group in range(schema.num_row_groups):
        for name in fields:
            item = schema.metadata.row_group(group).column(
                schema.schema.names.index(name)
            )
            first = min(
                v
                for v in (item.dictionary_page_offset, item.data_page_offset)
                if v is not None and v >= 0
            )
            spans[(first, first + item.total_compressed_size - 1)] = [group, name]
    dest = folder / f"site{site}.sparse.parquet"
    with dest.with_suffix(".partial").open("wb") as stream:
        stream.truncate(size)
        os.pwrite(stream.fileno(), b"PAR1", 0)
        os.pwrite(stream.fileno(), footer, start)

        def save(span):
            body = chunk(span)
            os.pwrite(stream.fileno(), body, span[0])
            return {
                "row_group": spans[span][0],
                "field": spans[span][1],
                "start": span[0],
                "end": span[1],
                "sha256": hashlib.sha256(body).hexdigest(),
            }

        with ThreadPoolExecutor(5) as pool:
            receipts = list(pool.map(save, spans))
    dest.with_suffix(".partial").replace(dest)
    audit = {
        "record": record,
        "file": filename,
        "url": url,
        "source_checksum": manifest["checksum"],
        "source_size": size,
        "raw_rows": schema.metadata.num_rows,
        "extracted": receipts,
        "footer_sha256": hashlib.sha256(footer).hexdigest(),
    }
    (folder / f"site{site}_chunks.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(
        site,
        "source chunks",
        len(receipts),
        "bytes",
        sum(r["end"] - r["start"] + 1 for r in receipts),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("site", type=int, choices=SOURCES)
    args = p.parse_args()
    fetch(args.root, args.site)
