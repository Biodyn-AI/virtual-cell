"""Issue the official pre-trained competitors on the same RNA count histories."""

import argparse
import json
from pathlib import Path

import numpy as np
from repeat_dry_mass_score import immutable
from repeat_erk_pulse_public import save_bank
from repeat_erk_pulse_source import digest
from repeat_kumo_regression import CHECKPOINTS
from repeat_rna_splicing_issue import design
from repeat_turnover_sparse_predict import public

ENGINES = ("tabdpt", "tabicl", "kumo_small", "kumo_medium", "kumo_large")


def run(root, engine, weights):
    reg = json.loads((root / "packet_registry.json").read_text())
    physical = root / "inputs/physical_packet.npz"
    if digest(physical) != reg["packets"]["physical_packet"]:
        raise ValueError("Changed gene roster")
    with np.load(physical) as z:
        ids = z["query_ids"]
        fit_ids = z["train_ids"]
        _, baseline = design(z, "query")
    forecasts = {}
    for mode in ("direct", "residual"):
        path = root / "inputs" / (mode + ".npz")
        if digest(path) != reg["packets"][mode]:
            raise ValueError("Changed public model inputs")
        dest = root / "public_parts" / engine / (mode + ".npz")
        if not dest.exists():
            with np.load(path) as z:
                predictions = public(
                    z["train_X"], z["train_y"], z["test_X"], engine, weights
                )
            offset = 0 if mode == "direct" else baseline
            save_bank(
                dest,
                ids,
                {
                    f"public/{engine}/{mode}/{k}": np.clip(v + offset, 0, 1)
                    for k, v in predictions.items()
                },
                train_ids=fit_ids,
                input_hash=reg["packets"][mode],
            )
        with np.load(dest) as z:
            if (
                not np.array_equal(ids, z["ids"])
                or not np.array_equal(fit_ids, z["train_ids"])
                or str(z["input_hash"]) != reg["packets"][mode]
            ):
                raise ValueError("Changed public roster")
            forecasts.update(
                {str(n): z["values"][:, j] for j, n in enumerate(z["names"])}
            )
        print(engine, mode, len(ids), flush=True)
    dest = root / "parts" / (engine + ".npz")
    save_bank(dest, ids, forecasts)
    weight = CHECKPOINTS[engine[5:]] if engine.startswith("kumo_") else digest(weights)
    immutable(
        dest.with_suffix(".json"),
        {
            "bank": digest(dest),
            "plan": reg["plan"],
            "runtime": "local",
            "weights": weight,
            "input": reg["packets"]["physical_packet"],
            "issuer": digest(Path(__file__)),
            "methods": len(forecasts),
            "queries": len(ids),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("engine", choices=ENGINES)
    cli.add_argument("weights", type=Path)
    args = cli.parse_args()
    run(args.root, args.engine, args.weights)
