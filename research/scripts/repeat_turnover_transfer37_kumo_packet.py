"""Capture F37's original masked lower-input full/direct Kumo call before inference."""

import argparse
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def certify(local, train_x, train_y, query_x):
    train, query = local["train"], local["test"]
    ids, y, full = local["ids"], local["y"], local["full"]
    if not np.isnan(y[query]).all() or set(ids[train]) & set(ids[query]):
        raise ValueError("Receiving outcomes must be masked")
    if not all(
        np.array_equal(a, b, equal_nan=True)
        for a, b in ((train_x, full[train]), (train_y, y[train]), (query_x, full[query]))
    ):
        raise ValueError("Capture differs from the original full/direct design")
    return dict(train_x=train_x, train_y=train_y, query_x=query_x,
                train_ids=ids[train], query_ids=ids[query])


def capture(root, stage, size="medium"):
    if (root / "release.json").exists():
        raise ValueError("The original receiving cohort is already closed")
    feature = root / "models/nagoya_features.npz"
    source_receipt = root / "peptide/models/nagoya_peptides.json"
    if digest(feature) != json.loads(source_receipt.read_text())["lower_features"]:
        raise ValueError("Original masked feature archive has changed")
    issuer = root / "repro/repeat_turnover_multichemistry_fit.py"
    spec = importlib.util.spec_from_file_location("frozen_f37_issuer", issuer)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    stage.mkdir(exist_ok=True, parents=True)
    packet = stage / "packet.npz"

    class Captured(Exception):
        """Stop the original issuer at its first public model call."""

    def intercept(x, y, q, engine, weights):
        if engine != "kumo_"+size:
            raise ValueError("Unexpected public model")
        with np.load(feature, allow_pickle=False) as local:
            save_npz(packet, certify(local, x, y, q))
        raise Captured

    with patch.object(original, "public", intercept):
        try:
            original.issue(root, "nagoya", "kumo_"+size, None)
        except Captured:
            pass
        else:
            raise RuntimeError("The original issuer never requested a public forecast")
    save_json(stage / "packet.json", {
        "study": "F37", "site": "nagoya", "size": size, "design": "full/direct",
        "packet": digest(packet), "source_features": digest(feature),
        "source_receipt": digest(source_receipt), "original_issuer": digest(issuer),
        "capture_code": digest(Path(__file__)),
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("stage", type=Path)
    cli.add_argument("--size", choices=("small","medium","large"), default="medium")
    opt = cli.parse_args()
    capture(opt.root, opt.stage, opt.size)
