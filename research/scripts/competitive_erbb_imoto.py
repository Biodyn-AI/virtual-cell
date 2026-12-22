"""Run every released Imoto parameter set with its original SciPy solver and observers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np


MINUTES = [0, 5, 10, 15, 20, 30, 40, 45, 60, 90, 120]
LINES = ('MCF7', 'BT474', 'MDAMB231', 'SKBR3')


def simulate_member(job):
    line, member, *extra = job
    source_line = 'MCF7' if line == 'T47D' else line
    model = importlib.import_module(source_line)
    directory = Path(source_line) / 'out' / str(member)
    generation = int(np.load(directory / 'generation.npy').item())
    parameters, initial = model.SearchParam().update(np.load(directory / f'fit_param{generation}.npy'))
    if line == 'T47D':
        import load_csv
        import pandas as pd
        column = pd.read_csv(extra[0], index_col=0)['T47D']
        if not column.index.equals(load_csv.CCLE.index):
            raise ValueError('T47D gene roster differs')
        load_csv.CCLE['T47D'] = column
        parameters, initial = load_csv.mul_ratio2mcf7(parameters, initial, 'T47D', 'CCLE')
    sim = model.NumericalSimulation()
    v, c = model.V, model.C
    args = tuple(parameters)
    initial[v.E] = initial[v.H] = 0.
    steady = sim._get_steady_state(sim.diffeq, initial, args)
    if steady is None or len(steady) == 0:
        raise ValueError(f'Steady-state failure for {line} member {member}')
    volumes = parameters[c.Vn] / parameters[c.Vc]
    doses = {}
    for dose in ([10.] if line == 'BT474' else [10., 5.]):
        paired = []
        for ligand in (v.E, v.H):
            start = list(steady)
            start[v.E] = start[v.H] = 0.
            start[ligand] = dose
            times, amounts = sim._solveode(sim.diffeq, start, sim.t, args)
            if times[-1] != sim.t[-1] or not np.isfinite(amounts).all():
                raise ValueError(f'Incomplete trajectory for {job}, ligand {ligand}, dose {dose}')
            erk = (amounts[:, v.pERKn] + amounts[:, v.ppERKn]) * volumes + amounts[:, v.pERKc] + amounts[:, v.ppERKc]
            akt = amounts[:, v.Aktstar]
            fos = amounts[:, v.pcFOSn] * volumes + amounts[:, v.pcFOSc]
            paired.append(np.array([erk, akt, fos]))
        dense = np.array(paired)
        peaks = dense.max(axis=(0, 2))
        if np.any(peaks <= 0):
            raise ValueError('Expected a positive peak for each released observable')
        # Author ensemble assigns each parameter set unit peak across both ligand trajectories.
        doses[str(int(dose))] = (dense[:, :, np.array(MINUTES) * 60] / peaks[None, :, None]).tolist()
    return {'line': line, 'member': member, 'generation': generation, 'doses': doses}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--t47d-expression', type=Path)
    args = parser.parse_args()
    extension = args.t47d_expression.resolve() if args.t47d_expression else None
    release, output = args.release.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(release / 'python')
    sys.path.insert(0, str(Path.cwd()))
    jobs = [(line, member) for member in range(1, 31) for line in LINES
            if not (output / f'{line}-{member}.json').exists()]
    if extension:
        jobs = [('T47D', n, str(extension)) for n in range(1, 31) if not (output / f'T47D-{n}.json').exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        for run in pool.map(simulate_member, jobs, chunksize=1):
            filename = output / f'{run["line"]}-{run["member"]}.json'
            partial = filename.with_suffix('.part')
            partial.write_text(json.dumps(run, separators=(',', ':'), allow_nan=False))
            partial.replace(filename)
            print(filename.name, flush=True)


if __name__ == '__main__':
    main()
