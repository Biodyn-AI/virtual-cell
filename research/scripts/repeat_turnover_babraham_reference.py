"""Preserve the public, sample-independent spectral prediction before individual culture searches."""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import h5py
from repeat_turnover_babraham_workflow import search_config
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def preserve(root):
    folder = root / "native_early/A"
    ref = folder / "identification/speclib.hdf"
    dest = root / "source/predicted_library"
    dest.mkdir(exist_ok=True, parents=True)
    target = dest / "human_reference.hdf"
    config = json.loads((folder / "alphadia.json").read_text())
    if config != search_config():
        raise ValueError("Original premeasurement prediction settings differ")
    events = folder / "identification/quant/Human-02_DIA/events.jsonl"
    start = next(
        json.loads(line)["absolute_time"]
        for line in events.read_text().splitlines()
        if json.loads(line).get("name") == "loading_data"
    )
    if ref.stat().st_mtime >= datetime.fromisoformat(start).timestamp():
        raise ValueError("Spectral library postdates native sample loading")
    with h5py.File(ref) as f:
        rows = f["library/precursor_df"]
        required = {
            "sequence",
            "precursor_mz",
            "charge",
            "rt_pred",
            "rt_norm_pred",
            "ccs_pred",
            "instrument",
        }
        if not required <= set(rows) or set(rows) & {
            "run",
            "qval",
            "rt_observed",
            "rt_calibrated",
            "precursor.intensity",
        }:
            raise ValueError(
                "Library contains measured features or misses original prediction fields"
            )
        count = len(rows["sequence"])
        fields = sorted(rows.keys())
    if not target.is_file():
        # Both names reference the identical sealed file, conserving external storage.
        os.link(ref, target)
    if not os.path.samefile(ref, target):
        raise ValueError(
            "Shared reference differs from original sequence-only artifact"
        )
    source = root / "source/UP000005640_reviewed.fasta"
    manifest = json.loads(source.with_suffix(".json").read_text())
    if digest(source) != manifest["uncompressed_sha256"]:
        raise ValueError("Original reviewed human protein sequence archive differs")
    deployment = json.loads((root / "runtime/deployment.json").read_text())
    save_json(
        dest / "receipt.json",
        {
            "origin": "FASTA and public PeptDeep weights",
            "native_search_inputs": 0,
            "dataset_calibration": False,
            "precursors": count,
            "precursor_columns": fields,
            "alpha_config": config,
            "library_sha256": digest(target),
            "bytes": target.stat().st_size,
            "source_fasta_sha256": manifest["uncompressed_sha256"],
            "weights_sha256": deployment["weight_sha256"],
            "frozen_dependencies_sha256": deployment["lock_sha256"],
            "published_search_engine": deployment["official_version"],
            "library_finished": datetime.fromtimestamp(ref.stat().st_mtime)
            .astimezone()
            .isoformat(),
            "native_loading_began": start,
            "physical_source": str(ref.relative_to(root)),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    preserve(cli.parse_args().root)
