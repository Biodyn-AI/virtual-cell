"""Use the published TabICLv2 regressor with a pinned checkpoint and equal inputs."""

import argparse
import ctypes
import os
from pathlib import Path
import shutil
import sys
import tarfile
import numpy as np


def tabicl_predict(
    train_X, train_y_1d, test_X, weights, device, n_estimators=8, query_batch_size=None
):
    from tabicl import TabICLRegressor

    estimator = TabICLRegressor(
        model_path=weights,
        allow_auto_download=False,
        device=device,
        n_estimators=n_estimators,
        batch_size=4,
        kv_cache=query_batch_size is not None,
        n_jobs=1,
        use_fa3=False,
        offload_mode=False,
        random_state=42,
    )
    estimator.fit(train_X, train_y_1d)
    size = len(test_X) if query_batch_size is None else query_batch_size
    pieces = {"mean": [], "median": []}
    for start in range(0, len(test_X), size):
        pred = estimator.predict(
            test_X[start : start + size], output_type=["mean", "median"]
        )
        for k, v in pred.items():
            pieces[k].append(np.asarray(v).reshape(-1))
    return {k: np.concatenate(v) for k, v in pieces.items()}


def execute_bundle(program, arguments):
    """Stream checkpoint and masked inputs to anonymous Linux files on a storage-limited host."""
    inputs = {}
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as archive:
        for member in archive:
            if member.name not in ("inputs.npz", "weights.ckpt") or not member.isfile():
                continue
            if member.name in inputs:
                raise ValueError("Duplicate input archive member")
            # Some standalone CPython builds omit the Linux wrapper while
            # glibc still provides the kernel-backed anonymous file primitive.
            if hasattr(os, "memfd_create"):
                fd = os.memfd_create(member.name)
            else:
                create = ctypes.CDLL(None, use_errno=True).memfd_create
                create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
                fd = create(member.name.encode(), 0)
                if fd < 0:
                    raise OSError(ctypes.get_errno(), "memfd_create failed")
            with os.fdopen(os.dup(fd), "wb") as target:
                shutil.copyfileobj(archive.extractfile(member), target)
            os.lseek(fd, 0, os.SEEK_SET)
            os.set_inheritable(fd, True)
            inputs[member.name] = f"/proc/self/fd/{fd}"
    if set(inputs) != {"inputs.npz", "weights.ckpt"}:
        raise ValueError("Expected both a local checkpoint and a masked input archive")
    os.execv(
        sys.executable,
        [
            sys.executable,
            str(program),
            "--inputs",
            inputs["inputs.npz"],
            "--weights",
            inputs["weights.ckpt"],
            *arguments,
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    execute_bundle(args.program, args.arguments)
