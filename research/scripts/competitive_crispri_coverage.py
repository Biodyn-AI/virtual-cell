"""Audit intervention and output coverage of the sealed cross-cell prediction banks."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from competitive_crispri import DEV, dump, load


def coverage(bank, seal):
    frozen = load(seal)
    sources, measured = {}, {}
    for screen in DEV:
        with np.load(bank / (screen + '.npz')) as raw:
            sizes = raw['count']
            available = np.isfinite(raw['effect'])
        for i, target in enumerate(frozen['targets']):
            sources.setdefault(target, {})
            if sizes[i] >= 50:
                sources[target][screen] = int(sizes[i])
        measured[screen] = available
    unions = np.any(list(measured.values()), axis=0).sum(axis=1)
    return dict(source_cells=sources, measured_genes_any_donor={t: int(n) for t, n in zip(frozen['targets'], unions)},
                total_outputs=len(frozen['genes']), frozen_sha256=hashlib.sha256(seal.read_bytes()).hexdigest())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('bank', 'seal', 'output'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    dump(args.output, coverage(args.bank, args.seal))
