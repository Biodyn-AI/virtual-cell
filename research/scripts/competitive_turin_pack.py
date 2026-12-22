"""Save the two R-derived Turin gene-by-target contrasts on explicit numeric axes."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np


def pack(table, output):
    with gzip.open(table, "rt", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        symbol, *targets = next(rows)
        if symbol != "symbol" or not targets or len(set(targets)) != len(targets):
            raise ValueError("Invalid target axis")
        genes, effects = [], []
        for gene, *values in rows:
            if not gene.strip() or len(values) != len(targets):
                raise ValueError("Invalid readout row")
            genes.append(gene)
            effects.append([float(value) for value in values])
    effect = np.asarray(effects, dtype=np.float64).T
    if len(set(genes)) != len(genes) or not np.isfinite(effect).all():
        raise ValueError("Duplicate gene or nonfinite response")
    np.savez_compressed(output, genes=np.array(genes), targets=np.array(targets), effect=effect)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.table, args.output)
