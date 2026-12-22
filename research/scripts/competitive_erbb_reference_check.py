"""Check the 10 nM ensemble adapter directly against the released simulate method."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from competitive_erbb_imoto import LINES, MINUTES


def check(scratch):
    scratch = scratch.resolve()
    os.chdir(scratch / 'imoto/python')
    sys.path.insert(0, str(Path.cwd()))
    errors = {}
    for line in LINES:
        model = importlib.import_module(line)
        member = json.loads((scratch / f'members/{line}-1.json').read_text())
        x, y = model.SearchParam().update(np.load(Path(line) / 'out/1' / f'fit_param{member["generation"]}.npy'))
        original = model.NumericalSimulation()
        if original.simulate(x, y) is False:
            raise ValueError('Released simulation did not converge')
        # Published axes are marker, second, ligand. The adapter stores ligand, marker, minute.
        dense = original.simulations[[1, 0, 2]].transpose(2, 0, 1)
        maximum = dense.max(axis=(0, 2))
        shaped = dense[:, :, np.array(MINUTES) * 60] / maximum[None, :, None]
        error = float(np.max(np.abs(shaped - member['doses']['10'])))
        if error > 1e-7:
            raise ValueError(f'Adapter disagrees for {line}: {error}')
        errors[line] = error
    return errors


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scratch', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    output = args.output.resolve()
    output.write_text(json.dumps(check(args.scratch), sort_keys=True))
