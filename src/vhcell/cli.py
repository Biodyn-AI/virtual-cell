"""Portable interface to the signed relative-state circuit in study 594."""

import argparse
import json
import math
from pathlib import Path

from vhcell.systems_cell import MODES, Circuit, simulate
from vhcell.systems_regulation import Evidence


def edges(rows):
    """Keep direction explicit and reject duplicate edges before dictionary conversion."""
    result = {}
    for source, target, weight in rows:
        key = source, target
        if not all(isinstance(s, str) and s.strip() for s in key):
            raise ValueError("Both endpoints must be nonempty strings")
        if key in result or not math.isfinite(weight) or not weight:
            raise ValueError(f"Duplicate or invalid edge {key}")
        result[key] = weight
    return result


def run(spec, mode="full"):
    """Simulate one circuit and expose the order of every output axis."""
    known = {
        "signaling",
        "transcription",
        "demand",
        "minutes",
        "driver",
        "rna_minutes",
        "protein_minutes",
        "spans",
    }
    if unexpected := spec.keys() - known:
        raise ValueError(f"Unknown fields {sorted(unexpected)}")
    regulation = edges(spec["transcription"])
    if not regulation:
        raise ValueError("Provide at least one transcription target")
    genes = {target for _, target in regulation}
    for key in ("rna_minutes", "protein_minutes", "spans", "demand"):
        values = spec.get(key, {})
        if values.keys() - genes:
            raise ValueError(f"{key} includes non-target genes")
        for value in values.values():
            if not math.isfinite(value) or value < 0 or (key != "demand" and not value):
                raise ValueError(f"Invalid value in {key}")
    circuit = Circuit(
        Evidence(
            catalog={},
            signaling=edges(spec["signaling"]),
            transcription=regulation,
            demand=spec["demand"],
            spans=spec.get("spans", {}),
            rna_minutes=spec.get("rna_minutes", {}),
            protein_minutes=spec.get("protein_minutes", {}),
        )
    )
    states = simulate(circuit, spec["minutes"], spec["driver"], mode=mode)
    return {
        "mode": mode,
        "minutes": spec["minutes"],
        "genes": list(circuit.genes),
        "nodes": list(circuit.nodes),
        "activity": states["activity"].tolist(),
        "allocation": states["allocation"].tolist(),
        **{
            f"{stage}_log2": states[stage].tolist()
            for stage in ("precursor", "rna", "protein")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "circuit", type=Path, help="JSON file describing a signed circuit"
    )
    parser.add_argument("--mode", choices=MODES, default="full")
    args = parser.parse_args()
    try:
        values = run(json.loads(args.circuit.read_text(encoding="utf-8")), args.mode)
        print(json.dumps(values, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
