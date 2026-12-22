"""Issue study 601 from study 594's authenticated evidence and kinase curves only."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy

from scripts.systems_cell_issue import SOURCES, NATIVE
from vhcell.systems_adaptation import compile_network, MODES, simulate
from vhcell.systems_cell import CLOCKS
from vhcell.systems_regulation import load_evidence


ROOT = Path(__file__).resolve().parents[1]
PLAN = 'docs/systems_adaptation_plan.md'
INPUTS = {
    'issued/drivers.json': '4b6d38dcf88065b3f4672bfb9612fe749c1074410dcf684741cfcbceb57cb005',
    **{'sources/'+name: digest for name, digest in SOURCES.items()},
}
CHASE = 'results/human_mature_rna_chase_fit.json.gz'
PINS = {
    PLAN: '1eafe1a3fd84d5dad5a011f3f9960139f314e62daad8f83da1b3ff1aef3c15d1',
    'src/vhcell/systems_regulation.py': '34ef76228c7c83e85f096035f4efb77067bd52a1d47d6cec2dde20134bdd0dc7',
    'src/vhcell/systems_cell.py': 'e790d6a5d68f76a1ef9acecab3dd7d0ccca8b6015c7026e1e21fb14e3af54821',
    'scripts/systems_cell_issue.py': '5ad53ffb27579cebbfb429697ed12ec18904668d067a8faf94c29cf411f2d28d',
    CHASE: NATIVE[Path(CHASE).name],
}
FILES = ('src/vhcell/systems_adaptation.py', 'scripts/systems_adaptation_issue.py',
         'tests/test_systems_adaptation.py')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(folder, pins):
    for path, expected in pins.items():
        if digest(folder/path) != expected:
            raise ValueError(f'Checksum mismatch for {path}')


def read_inputs(parent):
    verify(parent, INPUTS)
    verify(ROOT, PINS)
    drivers = json.loads((parent/'issued'/'drivers.json').read_text())
    return load_evidence(parent/'sources', ROOT/CHASE), drivers


def issue(parent, output):
    start = time.monotonic()
    code = {path: digest(ROOT/path) for path in FILES}
    evidence, drivers = read_inputs(parent)
    net = compile_network(evidence)
    genes = set(net.genes)
    coverage = dict(genes=len(genes), nodes=len(net.nodes), rna=len(genes & evidence.rna_minutes.keys()),
                    span=len(genes & evidence.spans.keys()), protein=len(genes & evidence.protein_minutes.keys()),
                    signed_signaling=net.signal.nnz, signed_transcription=net.transcription.nnz)
    print('Coverage', coverage, flush=True)
    output.mkdir(exist_ok=False)
    files, summary = {}, {}
    channels = ('rna', 'protein')
    for mode in MODES:
        driver = drivers['standard' if mode == 'standard' else 'tight']
        curves = simulate(evidence, CLOCKS, driver, mode)
        np.testing.assert_array_equal(curves['genes'], net.genes)
        np.testing.assert_array_equal(curves['minutes'], CLOCKS)
        path = output/(mode+'.npz')
        with path.open('xb') as stream:
            np.savez_compressed(stream, **curves)
        files[path.name] = digest(path)
        with np.load(path, allow_pickle=False) as saved:
            for key, values in curves.items():
                np.testing.assert_array_equal(saved[key], values)
        if mode == 'full':
            full = curves
        if mode == 'zero':
            for key in channels:
                np.testing.assert_array_equal(curves[key], 0.)
        summary[mode] = {}
        for key in channels:
            values = curves[key]
            summary[mode][key] = dict(
                changed=int((np.max(np.abs(values), axis=0) > .001).sum()),
                max_abs=float(np.max(np.abs(values))),
                max_delta=float(np.max(np.abs(values-full[key]))),
                mean_by_minute=values.mean(axis=1).tolist(),
            )
        print(mode, round(time.monotonic()-start, 2), 'seconds', files[path.name], flush=True)
    with np.load(output/'no_erk.npz') as akt, np.load(output/'no_akt.npz') as erk:
        gap = {key: float(np.max(np.abs(akt[key]+erk[key]-full[key]))) for key in channels}
    if max(gap.values()) > 1e-10:
        raise ArithmeticError('Branch superposition failed')
    verify(ROOT, code | PINS)
    verify(parent, INPUTS)
    report = dict(study=601, sources=INPUTS, code=code | PINS, counts=coverage, minutes=CLOCKS,
                  max_recurrent=net.max_recurrent, max_signal=net.max_signal,
                  max_transcription=net.max_transcription, superposition_gap=gap,
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  modes=summary, files=files)
    path = output/'issued.json'
    with path.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print('Issued', digest(path), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path, help='Directory containing the 594 inputs')
    parser.add_argument('output', type=Path, help='New directory for the 601 forecast bank')
    args = parser.parse_args()
    issue(args.parent, args.output)
