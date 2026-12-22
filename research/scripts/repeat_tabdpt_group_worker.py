"""Combine eight TabDPT regression ensembles on one allocation while retaining original query batches."""

import hashlib
import io
import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np


def reduced_blocks(source, forward, start_regression=16):
    # Reuse the identical transformed calibration inputs, with eight independent feature permutations.
    contexts = [
        (source[f"case_{n:02d}_ctx"], source[f"case_{n:02d}_y"]) for n in range(8)
    ]
    for j in source["indices"].tolist():
        summed = None
        for n, (context, observed) in enumerate(contexts):
            query = source[f"case_{n:02d}_query_{j:02d}"]
            x = np.concatenate((context, query), axis=1)
            raw = forward(x, observed)
            current = raw[:, 0, start_regression:]
            if not np.isfinite(current).all():
                raise ValueError("Nonfinite ensemble")
            if summed is None:
                summed = current.copy()
            else:
                # The published _ensemble_predict adds logits in seeded iteration order in float32.
                summed += current
            del raw, current, x, query
        yield j, summed / np.float32(8)


def work(packet_sha):
    import repeat_tabdpt_resident_worker as network

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise ValueError("Expected free research GPU 3")
    state = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "3",
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    if any(float(v) > 8 for v in state.strip().split(",")):
        raise RuntimeError("Designated GPU is occupied")
    memory = next(
        s
        for s in Path("/proc/meminfo").read_text().splitlines()
        if s.startswith("MemAvailable:")
    )
    if int(memory.split()[1]) < 650000:
        raise RuntimeError("Insufficient memory headroom")
    packet = sys.stdin.buffer.read()
    if hashlib.sha256(packet).hexdigest() != packet_sha:
        raise ValueError("Different receiving inputs")
    with urllib.request.urlopen(network.PUBLICATION, timeout=60) as raw:
        if raw.status != 200:
            raise ValueError("Incomplete original checkpoint")
        products = network.hydrate(raw)
    network.emit("loaded", checkpoint=network.PINNED)

    def predict(x, y):
        return network.forward(
            x, y, products.small, products.linear, products.attention
        )

    with (
        np.load(io.BytesIO(packet), allow_pickle=False) as source,
        zipfile.ZipFile(
            sys.stdout.buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2
        ) as outputs,
    ):
        for index, value in reduced_blocks(source, predict):
            # Flush each block to SSH, leaving space for the next physical query batch.
            with outputs.open(f"block_{index:02d}.npy", "w") as stream:
                np.lib.format.write_array(stream, value, allow_pickle=False)
            sys.stdout.buffer.flush()
            network.emit("block", index=index, rows=len(value))
    network.emit("complete", packet_sha256=packet_sha)
