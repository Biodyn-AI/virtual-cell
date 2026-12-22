"""Issue every original regression logit for multiple receiving batches on one GPU allocation."""

import argparse
import json
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from repeat_tabdpt_group import digest
from repeat_tabdpt_resident import issue, validate_inputs, validate_outputs


def install(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial") as f:
        write(f)
        f.flush()
        try:
            os.link(f.name, path)
        except FileExistsError:
            if digest(Path(f.name)) != digest(path):
                raise ValueError(f"Existing numerical artifact differs: {path.name}")


def join_inputs(source, packed):
    capture = json.loads((source / "capture.json").read_text())
    if (
        not 1
        <= capture["chunks"]
        == len(capture["issues"])
        == len(capture["sizes"])
        <= 16
    ):
        raise ValueError("Invalid acquisition batch count")

    def write(file):
        with zipfile.ZipFile(
            file, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2
        ) as joined:
            for j, (checksum, rows) in enumerate(
                zip(capture["issues"], capture["sizes"], strict=True)
            ):
                original = source / f"chunk_{j:02d}.npz"
                if digest(original) != checksum:
                    raise ValueError("Original captured input SHA changed")
                with np.load(original, allow_pickle=False) as z:
                    shapes = validate_inputs(z)
                    if list(shapes) != [f"case_{i:02d}" for i in range(8)] or set(
                        shapes.values()
                    ) != {(rows, 1, 2064)}:
                        raise ValueError(
                            "Different ensemble, receiving rows or batch size"
                        )
                    for key in sorted(z.files):
                        with joined.open(f"block_{j:02d}_{key}.npy", "w") as dest:
                            np.lib.format.write_array(dest, z[key], allow_pickle=False)

    install(packed, write)
    return capture


def split_outputs(source, directory, capture, raw, receipt, cached):
    if digest(raw) != receipt["output_sha256"]:
        raise ValueError("Combined GPU forecast checksum changed")
    with np.load(raw, allow_pickle=False) as predictions:
        expected = {
            f"block_{j:02d}_case_{i:02d}": (rows, 1, 2064)
            for j, rows in enumerate(capture["sizes"])
            for i in range(8)
        }
        if set(predictions) != set(expected):
            raise ValueError("Missing or unexpected raw ensemble output")
        validate_outputs(predictions, expected)
        for j, checksum in enumerate(capture["issues"]):
            if checksum != digest(source / f"chunk_{j:02d}.npz"):
                raise ValueError("Signed original batch changed")
            output = directory / f"gpu_logits_{j:02d}.npz"
            seed_values = {
                f"case_{i:02d}": predictions[f"block_{j:02d}_case_{i:02d}"]
                for i in range(8)
            }
            install(
                output, lambda f, arrays=seed_values: np.savez_compressed(f, **arrays)
            )
            evidence = dict(
                receipt,
                grouped_output_sha256=receipt["output_sha256"],
                source_capture_sha256=digest(source / "capture.json"),
                input_sha256=checksum,
                output_sha256=digest(output),
                cached_contexts=cached,
                original_query_batch=j,
            )
            install(
                output.with_suffix(".json"),
                lambda f, proof=evidence: f.write(
                    (json.dumps(proof, indent=2) + "\n").encode()
                ),
            )


def run(source, destination, host, cached):
    packet, raw = destination / "joined_input.npz", destination / "joined_logits.npz"
    capture = join_inputs(source, packet)
    proof = issue(packet, raw, host, cache_context=cached)
    split_outputs(source, destination, capture, raw, proof, cached)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--host", default="ihor1")
    parser.add_argument("--cache-context", action="store_true")
    args = parser.parse_args()
    run(args.source, args.destination, args.host, args.cache_context)
