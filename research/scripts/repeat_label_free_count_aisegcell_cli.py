"""Verify an original ETH CPU CLI foreground mask against the compact numerical receiver."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from repeat_label_free_count_aisegcell import source_image
from repeat_label_free_count_issue import digest, protected_json
from skimage.io import imread
from tifffile import imwrite


def verify(jump, original):
    import torch
    from aisegcell.aisegcell import predict

    root = jump / "literature/aisegcell"
    scratch = root / "cli_parity"
    scratch.mkdir(exist_ok=True)
    physical = next(
        r
        for r in json.loads((original / "history/roster.json").read_text())
        if r["site"] == "Munich"
    )
    key = physical["field"]
    original_path = original / "compute_inputs/images/history" / (key + ".npz")
    image = source_image(original_path)
    image_path = scratch / "original_plane.tif"
    out = scratch / "published_native_mask.png"
    if not image_path.exists():
        imwrite(image_path, image)
    if not np.array_equal(imread(image_path), image):
        raise ValueError("CLI input and original optical array differ")
    paths = scratch / "input.csv"
    with paths.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("bf", "out"))
        writer.writeheader()
        writer.writerow({"bf": str(image_path), "out": str(out)})
    torch.set_num_threads(1)
    if not out.exists():
        predict(
            str(paths),
            str(root / "checkpoint.ckpt"),
            ["cpu"],
            str(scratch / "author_logs"),
            "_mask",
        )
    author = imread(out)
    with np.load(
        root / "measurements/Munich" / (key + ".native.npz"), allow_pickle=False
    ) as z:
        reproduced = z["mask"]
    if author.shape != reproduced.shape or not np.array_equal(author > 0, reproduced):
        raise ValueError(
            "Direct numerical field disagrees with the original published prediction CLI"
        )
    protected_json(
        root / "native_cli_agreement.json",
        {
            "historical_field": key,
            "shape": image.shape,
            "identical_mask_pixels": image.size,
            "foreground_pixels": int(reproduced.sum()),
            "source_pixels_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            "author_png_sha256": digest(out),
            "checkpoint_sha256": digest(root / "checkpoint.ckpt"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jump", type=Path)
    p.add_argument("original", type=Path)
    args = p.parse_args()
    verify(args.jump, args.original)
