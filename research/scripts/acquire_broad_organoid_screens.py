"""Archive an ID-aligned public Breadbox screen matrix without inspecting response statistics."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

MATRIX_ID = "fb09c6db-3ea3-4647-9c92-100b6cbda9e0"
MATRIX_URL = (
    f"https://depmap.org/portal/breadbox/datasets/matrix/{MATRIX_ID}?strict=true"
)
CLIENT = "VirtualCellProject/1.0 (public research gene effect validation)"


def align_chunk(body, screens, genes):
    if set(body) != set(genes):
        raise ValueError("Public response has unexpected gene identifiers")
    sample_ids = set(screens)
    if any(set(body[g]) != sample_ids for g in genes):
        raise ValueError("Public response has unexpected screen identifiers")
    return np.array(
        [[body[gene][screen] for gene in genes] for screen in screens], dtype=float
    )


def align_control(body, genes, n_screens):
    if set(body) != {"mean", "count"} or any(
        set(row) != set(genes) for row in body.values()
    ):
        raise ValueError("Public aggregate has unexpected axes")
    summary = np.array(
        [[body[k][gene] for gene in genes] for k in ("mean", "count")], dtype=float
    )
    count = summary[1]
    if not np.all(
        np.isfinite(count)
        & (count >= 0)
        & (count <= n_screens)
        & (count == np.floor(count))
    ):
        raise ValueError("Invalid count of screened samples")
    return summary


def read_chunk(folder, screens, genes, first, control, url=MATRIX_URL):
    body = {
        "samples": screens,
        "sample_identifier": "id",
        "features": genes,
        "feature_identifier": "id",
    }
    if control:
        body["aggregate"] = {
            "aggregate_by": "samples",
            "aggregation": ["mean", "count"],
        }

    def align(parsed):
        return (
            align_control(parsed, genes, len(screens))
            if control
            else align_chunk(parsed, screens, genes)
        )

    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    stamp = hashlib.sha256(encoded).hexdigest()[:16]
    path = folder / f"{first:05d}_{len(genes)}_{stamp}.json.gz"
    if not path.exists():
        request = Request(
            url,
            method="POST",
            data=encoded,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "Accept-Encoding": "gzip",
                "User-Agent": CLIENT,
            },
        )
        # Retry ordinary gateway and network timeouts. All other HTTP errors are final.
        for attempt in range(4):
            try:
                with urlopen(request, timeout=100) as response:
                    if response.headers.get_content_type() != "application/json":
                        raise ValueError("Breadbox did not return JSON")
                    raw = response.read()
                    if response.headers.get("Content-Encoding") == "gzip":
                        raw = gzip.decompress(raw)
                parsed = json.loads(raw)
                aligned = align(parsed)
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(gzip.compress(raw, compresslevel=5, mtime=0))
                tmp.replace(path)
                break
            except (HTTPError, URLError, TimeoutError) as error:
                if attempt == 3 or (
                    isinstance(error, HTTPError)
                    and error.code not in [429, 500, 502, 503, 504]
                ):
                    raise
                time.sleep(2 ** (attempt + 1))
    else:
        aligned = align(json.loads(gzip.decompress(path.read_bytes())))
    print(
        f"Validated schema of {len(screens)} screens × {len(genes)} genes at column {first}",
        flush=True,
    )
    return aligned, {
        "name": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "request_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def acquire(folder, registry, output, control=False):
    sample_metadata = json.loads(registry.read_text())
    features = json.loads((folder / "screen-features.json").read_text())
    available = {
        x["id"] for x in json.loads((folder / "screen-samples.json").read_text())
    }
    screens = [a["ScreenID"] for a in sample_metadata]
    models = [a["ModelID"] for a in sample_metadata]
    entrez = [g["id"] for g in features]
    symbols = [g["label"] for g in features]
    if (
        len(set(screens)) != len(screens)
        or not set(screens) <= available
        or len(set(entrez)) != len(entrez)
    ):
        raise ValueError("Invalid axes")
    dataset = next(
        x
        for x in json.loads((folder / "breadbox_datasets.json").read_text())
        if x["id"] == MATRIX_ID
    )
    if (
        dataset["given_id"],
        dataset["sample_type_name"],
        dataset["feature_type_name"],
        dataset["units"],
    ) != ("ScreenGeneEffect", "screen", "gene", "Gene effect"):
        raise ValueError("Unexpected public dataset")
    raw_dir = folder / ("control_responses" if control else "matrix_responses")
    raw_dir.mkdir(exist_ok=True)
    starts = list(range(0, len(entrez), 768))
    with ThreadPoolExecutor(max_workers=4) as executor:
        jobs = [
            executor.submit(
                read_chunk, raw_dir, screens, entrez[i : i + 768], i, control
            )
            for i in starts
        ]
        pieces = [job.result() for job in jobs]
    matrix = np.concatenate([value for value, _ in pieces], axis=1)
    tmp = output.with_suffix(".partial.npz")
    numeric = (
        {"mean": matrix[0], "count": matrix[1].astype(int)}
        if control
        else {"gene_effect": matrix}
    )
    np.savez_compressed(
        tmp,
        screen=screens,
        model=models,
        entrez=entrez,
        symbol=symbols,
        **numeric,
    )
    tmp.replace(output)
    receipt = {
        "release": "DepMap Public 26Q3",
        "given_id": dataset["given_id"],
        "dataset_uuid": MATRIX_ID,
        "source": MATRIX_URL,
        "version_id": dataset["taiga_id"],
        "units": dataset["units"],
        "shape": list(matrix.shape),
        "n_queried_screens": len(screens),
        "statistic": (
            "gene mean and nonmissing count across screens"
            if control
            else "individual screen gene effect"
        ),
        "dtype": str(matrix.dtype),
        "matrix_archive": output.name,
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "registry_sha256": hashlib.sha256(registry.read_bytes()).hexdigest(),
        "chunks": [chunk for _, chunk in pieces],
    }
    output.with_suffix(".receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Archived {matrix.shape} public screen matrix as {output.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("registry", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--control-mean",
        action="store_true",
        help="Archive published per-gene mean and nonmissing count over the listed controls.",
    )
    args = parser.parse_args()
    acquire(args.folder, args.registry, args.output, args.control_mean)
