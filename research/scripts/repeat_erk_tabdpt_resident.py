"""Issue the published ERK TabDPT comparator on masked acquisition- and dose-matched cells."""

import argparse
import hashlib
import json
import zipfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def design(analyses, stage, family, group):
    from repeat_erk_endpoint_public import append_endpoint_inputs
    from repeat_erk_pulse_benchmarks import matrices
    from repeat_erk_pulse_public import (
        causal_templates,
        context_for_group,
        event_panels,
    )

    source = analyses / "2026-12-07-repeat-erk-pulse"
    train, query = event_panels(source)
    x, q = matrices(train, query)
    base, offset = causal_templates(train, query)
    x, q = np.c_[x, base], np.c_[q, offset]
    if family == 46:
        x, q, base, offset = append_endpoint_inputs(train, query, x, q)
    groups = query.groupby(["acquisition", "dose_rank"], sort=True).indices
    [(acquisition, dose, rows)] = [
        (a, d, ix) for (a, d), ix in groups.items() if f"{a}_{d:.8f}" == group
    ]
    calibrators = context_for_group(train, acquisition, dose, 4096)
    saved = stage / "matched_source.npz"
    with saved.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(
            stream,
            x=x[calibrators],
            q=q[rows],
            y=train.response.to_numpy()[calibrators],
            base=base[calibrators],
            offset=offset[rows],
            train_ids=train.id.to_numpy(str)[calibrators],
            ids=query.id.to_numpy(str)[rows],
        )
    saved.with_suffix(".partial").replace(saved)
    artifacts = [
        "repeat_erk_pulse_public.py",
        "repeat_erk_pulse_benchmarks.py",
        "repeat_erk_endpoint_public.py",
        "repeat_erk_endpoint_history.py",
        "repeat_turnover_sparse_predict.py",
        Path(__file__).name,
    ]
    proof = {
        "family": family,
        "matched_group": group,
        "rows": len(rows),
        "training": len(calibrators),
        "source_packet_sha256": sha(saved),
        "masked_event_registry_sha256": sha(source / "events/registry.json"),
        "scientific_code_sha256": {
            k: sha(Path(__file__).with_name(k)) for k in artifacts
        },
    }
    (stage / "masked_design_receipt.json").write_text(
        json.dumps(proof, indent=2) + "\n"
    )


def capture_inputs(saved, key, x, y):
    if not np.array_equal(saved[key + "_x"], x, equal_nan=True) or not np.array_equal(
        saved[key + "_y"], y, equal_nan=True
    ):
        raise ValueError("Different original estimator input or seed order")


def rebroadcast_regression(average, ensemble):
    # The upstream estimator sums eight tensors, then divides by eight. Multiplying an FP32
    # value by this power of two preserves it exactly and allows the original distribution
    # and final normalization on the host without transmitting all eight raw tensors.
    output = np.zeros((len(average), 1, 2064), dtype=np.float32)
    if ensemble == 0:
        output[:, 0, 16:] = average * np.float32(8)
    return output


def issue_mode(stage, analyses, mode, prepare):
    import torch
    from repeat_erk_pulse_public import save_bank
    from repeat_turnover_sparse_predict import public
    from tabdpt.model import TabDPTModel

    source = stage / "matched_source.npz"
    evidence = json.loads((stage / "masked_design_receipt.json").read_text())
    if sha(source) != evidence["source_packet_sha256"]:
        raise ValueError("Changed masked receiving panel")
    with np.load(source, allow_pickle=False) as ds:
        x, q, y, base, offset, ids, train_ids = (
            ds[k] for k in ("x", "q", "y", "base", "offset", "ids", "train_ids")
        )
    chunks = (len(q) + 255) // 256
    folder = stage / mode
    folder.mkdir(exist_ok=True)
    done = folder / ("capture.json" if prepare else "scored_contexts.json")
    if done.exists():
        return
    weights = (
        Path(
            (analyses / "2026-12-07-repeat-motion/repro/cache_path.txt")
            .read_text()
            .strip()
        )
        / "tabdpt1_3.safetensors"
    )
    original = TabDPTModel.forward
    count = 0
    with ExitStack() as stack:
        grouped = {}
        if prepare:
            archives = [
                stack.enter_context(
                    zipfile.ZipFile(
                        folder / f"chunk_{j:02d}.partial",
                        "w",
                        compression=zipfile.ZIP_DEFLATED,
                        compresslevel=2,
                    )
                )
                for j in range(chunks)
            ]
        else:
            hashes = json.loads((folder / "capture.json").read_text())["issues"]
            archives = []
            raw = {}
            for j, h in enumerate(hashes):
                path = folder / f"chunk_{j:02d}.npz"
                if sha(path) != h:
                    raise ValueError("Changed source context")
                archives.append(stack.enter_context(np.load(path, allow_pickle=False)))
            for path in sorted(folder.glob("group_*.npz")):
                if path.name.endswith("_input.npz"):
                    continue
                proof = json.loads(path.with_suffix(".json").read_text())
                if (
                    sha(path) != proof["output_sha256"]
                    or sha(folder / "capture.json") != proof["source_capture_sha256"]
                ):
                    raise ValueError("Changed reduced ensemble forecaster")
                forecast = stack.enter_context(np.load(path, allow_pickle=False))
                for key in forecast:
                    j = int(key.removeprefix("block_"))
                    if j in grouped:
                        raise ValueError("Repeated original query block")
                    grouped[j] = forecast
            for j in range(chunks):
                if j not in grouped:
                    path = folder / f"logits_{j:02d}.npz"
                    proof = json.loads(path.with_suffix(".json").read_text())
                    if (
                        sha(path) != proof["output_sha256"]
                        or hashes[j] != proof["input_sha256"]
                    ):
                        raise ValueError("Changed native ensemble forecaster")
                    raw[j] = stack.enter_context(np.load(path, allow_pickle=False))

        def evaluate(self, *, x_src, y_src, is_cls):
            nonlocal count
            ordinal, j = divmod(count, chunks)
            key = f"case_{ordinal:02d}"
            count += 1
            if is_cls or ordinal >= 8:
                raise ValueError("Different original estimator mode")
            xs = x_src.detach().cpu().contiguous().numpy()
            ys = y_src.detach().cpu().contiguous().numpy()
            if prepare:
                for suffix, a in [("x", xs), ("y", ys)]:
                    with archives[j].open(key + "_" + suffix + ".npy", "w") as stream:
                        np.lib.format.write_array(stream, a, allow_pickle=False)
                return torch.zeros(
                    (xs.shape[1] - ys.shape[1], xs.shape[0], 2064), dtype=torch.float32
                )
            capture_inputs(archives[j], key, xs, ys)
            if j in grouped:
                if ordinal == 0:
                    forecast = rebroadcast_regression(
                        grouped[j][f"block_{j:02d}"], ordinal
                    )
                else:
                    forecast = np.zeros(
                        (xs.shape[1] - ys.shape[1], 1, 2064), dtype=np.float32
                    )
            else:
                forecast = raw[j][key]
            return torch.from_numpy(forecast)

        TabDPTModel.forward = evaluate
        try:
            predictions = public(
                x, y if mode == "direct" else y - base, q, "tabdpt", weights
            )
        finally:
            TabDPTModel.forward = original
    if count != 8 * chunks:
        raise ValueError("Some original ensembles were omitted")
    if prepare:
        for j in range(chunks):
            (folder / f"chunk_{j:02d}.partial").replace(folder / f"chunk_{j:02d}.npz")
    else:
        save_bank(
            folder / "staged_bank.npz",
            ids,
            {
                n: v + (0 if mode == "direct" else offset)
                for n, v in predictions.items()
            },
            train_ids=train_ids,
        )
    done.write_text(
        json.dumps(
            {
                "matched_group": evidence["matched_group"],
                "mode": mode,
                "original_calls": count,
                "chunks": chunks,
                "query_rows": len(ids),
                "train_rows": len(train_ids),
                "source_sha256": sha(source),
                "issues": [sha(folder / f"chunk_{j:02d}.npz") for j in range(chunks)],
                "staged_bank_sha256": None
                if prepare
                else sha(folder / "staged_bank.npz"),
                "reduced_blocks": sorted(grouped),
                "estimator_sha256": sha(Path(__file__)),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("analyses", type=Path)
    parser.add_argument("action", choices=["prepare", "replay"])
    parser.add_argument("mode", choices=["direct", "residual"])
    parser.add_argument("--family", type=int, choices=[41, 46], required=True)
    parser.add_argument("--group", required=True)
    args = parser.parse_args()
    args.stage.mkdir(parents=True, exist_ok=True)
    proof = args.stage / "masked_design_receipt.json"
    if not proof.exists():
        design(args.analyses, args.stage, args.family, args.group)
    declared = json.loads(proof.read_text())
    if declared["family"] != args.family or declared["matched_group"] != args.group:
        raise ValueError("Existing receiving group has a different identity")
    issue_mode(args.stage, args.analyses, args.mode, args.action == "prepare")
