"""Research inference on one normalized RNA profile from 256–512 measured genes."""
import argparse
import json
from numbers import Real
from pathlib import Path

import numpy as np

from scripts.expand1123 import expanded
from scripts.score1114 import learned, predict


def query(record, genes):
    if not isinstance(record, dict) or len(record) < 256 or set(record).difference(genes):
        raise ValueError('Provide a JSON object with at least 256 measured visible genes')
    if not all(isinstance(v, Real) and not isinstance(v, bool) and np.isfinite(float(v))
               for v in record.values()):
        raise ValueError('Each measurement must be a finite log2 change')
    return np.array([[record.get(k, np.nan) for k in genes]], dtype=float)


def reconstruct(root, record, use_expansion=False):
    base = learned(root / 'dev/covariances.npz')
    if use_expansion:
        base = expanded(root, base)
    spec = json.loads(Path('results/mask1092_checkpoint.json').read_text())
    x = query(record, spec['visible'])
    pred = predict(base, x)[0]
    return dict(zip(spec['hidden'], pred.tolist(), strict=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('profile', type=Path)
    parser.add_argument('--expanded', action='store_true', help='Use the later 1123 training set')
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text())
    print(json.dumps(reconstruct(args.folder, profile, args.expanded), indent=2, allow_nan=False))
