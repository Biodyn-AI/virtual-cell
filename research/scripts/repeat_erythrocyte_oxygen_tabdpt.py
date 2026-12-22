"""Reissue grouped native TabDPT logits through the original oxygen-assay distribution code."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def grouped_files(capture, directory):
    sizes = json.loads(capture.read_text())["sizes"]
    source_hash = sha(capture)
    found = {}
    for bank in sorted(directory.glob("group_*.npz")):
        if bank.name.endswith("_input.npz"):
            continue
        proof = json.loads(bank.with_suffix(".json").read_text())
        if (
            proof["source_capture_sha256"] != source_hash
            or proof["output_sha256"] != sha(bank)
            or proof["ensembles"] != 8
        ):
            raise ValueError(f"Different source or GPU receipt for {bank}")
        with np.load(bank, allow_pickle=False) as batches:
            if set(batches.files) != set(proof["sizes"]):
                raise ValueError("Missing authenticated group keys")
            for key, rows in proof["sizes"].items():
                index = int(key.removeprefix("block_"))
                if not 0 <= index < len(sizes) or index in found:
                    raise ValueError(f"Invalid or repeated original block {index}")
                value = batches[key]
                if (
                    rows != sizes[index]
                    or value.shape != (rows, 2048)
                    or value.dtype != np.float32
                    or not np.isfinite(value).all()
                ):
                    raise ValueError(f"Invalid original shape or logits for {key}")
                found[index] = bank
    if set(found) != set(range(len(sizes))):
        raise ValueError("Incomplete original query batches")
    return found


def issue(model, weights, domain, mode, groups):
    # The source capture and parity runner are archived, unchanged, next to its
    # native tissues and program. PYTHONPATH supplies it, the official public
    # estimator and the project scripts, as pinned in the protocol.
    import f62_tabdpt_packets as packets
    from repeat_erk_tabdpt_resident import rebroadcast_regression

    stage = model / "tabdpt_bridge"
    checks = [
        stage / f"{configuration}-{cohort}" / "parity.json"
        for configuration in ("conditional-direct", "uncalibrated-dash_residual")
        for cohort in ("calibration", "receiving")
    ]
    for check in checks:
        verdict = json.loads(check.read_text())
        if not verdict["passed"] or verdict["capture_sha"] != sha(
            check.parent / "capture.json"
        ):
            raise ValueError(f"Failed F62 CPU/GPU equivalence at {check.parent.name}")
    folder = stage / f"{domain}-{mode}-full"
    capture_path = folder / "capture.json"
    capture = json.loads(capture_path.read_text())
    inputs = model / "parts" / f"{domain}_inputs.npz"
    if (
        capture["source_sha256"] != sha(inputs)
        or capture["checkpoint_sha256"] != sha(weights)
        or capture["panel"] != "full"
        or capture["domain"] != domain
        or capture["mode"] != mode
    ):
        raise ValueError("Clinical panel or published weights changed")
    by_block = grouped_files(capture_path, groups)
    original_load = np.load

    class EnsembleViews:
        def __init__(self, path, index):
            self.bank = original_load(path, allow_pickle=False)
            self.average = self.bank[f"block_{index:02d}"]

        def __getitem__(self, key):
            seed = int(key.removeprefix("case_"))
            return rebroadcast_regression(self.average, seed)

        def close(self):
            self.bank.close()

    def replay_load(path, *args, **kwargs):
        # Only the native model's 8-logit file is virtual. All clinical inputs
        # and per-seed upstream normalization arrays are read from their originals.
        if (
            isinstance(path, Path)
            and path.parent == folder
            and path.name.startswith("gpu_logits_")
        ):
            index = int(path.stem.removeprefix("gpu_logits_"))
            return EnsembleViews(by_block[index], index)
        return original_load(path, *args, **kwargs)

    with patch.object(packets.np, "load", replay_load):
        packets.run(model, domain, mode, "full", "gpu", weights, folder)
    estimates = {"mean": [], "median": []}
    ordered = []
    for index in range(len(by_block)):
        with np.load(
            folder / f"gpu_distribution_{index:02d}.npz", allow_pickle=False
        ) as distribution:
            for summary, series in estimates.items():
                series.append(distribution["base"] + distribution[summary].reshape(-1))
            ordered.extend(distribution["ids"])
    with np.load(inputs, allow_pickle=False) as original:
        np.testing.assert_array_equal(ordered, original["ids"])
    names = [f"public/tabdpt/{summary}/{mode}" for summary in estimates]
    values = np.stack(
        [np.clip(np.concatenate(series), 0, 100) for series in estimates.values()]
    )
    if values.shape != (2, len(ordered)) or not np.isfinite(values).all():
        raise ValueError("Missing original public outputs")
    candidate = folder / "candidate_bank.npz"
    with candidate.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(
            stream, ids=np.asarray(ordered), names=np.asarray(names), values=values
        )
    candidate.with_suffix(".partial").replace(candidate)
    proof = {
        "capture_sha256": sha(capture_path),
        "parity_sha256": {p.parent.name: sha(p) for p in checks},
        "grouped_outputs_sha256": {
            p.name: sha(p) for p in sorted(set(by_block.values()))
        },
        "distribution_receipt_sha256": sha(folder / "gpu.json"),
        "bank_sha256": sha(candidate),
    }
    candidate.with_suffix(".json").write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("weights", type=Path)
    cli.add_argument("domain", choices=("conditional", "uncalibrated"))
    cli.add_argument("mode", choices=("direct", "dash_residual"))
    cli.add_argument("groups", type=Path)
    issue(**vars(cli.parse_args()))
