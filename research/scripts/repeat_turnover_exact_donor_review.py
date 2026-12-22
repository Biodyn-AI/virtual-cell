"""Bind the exact donor enumeration to the original issued rows and all 324 published errors."""
import json
from pathlib import Path
import sys

import numpy as np
from repeat_p21_barr_issue import remote
from repeat_turnover_external_data import digest, verify_release
from repeat_turnover_sparse_source import save_json


def review(root, adapter):
    verify_release(root)
    source = Path(__file__).with_name('repeat_turnover_exact_donors.py')
    stage = root / 'controls/exact_donors'
    stage.mkdir(exist_ok=True)
    expected = json.loads((root / 'scores.json').read_text())
    truth = json.loads((root / 'truth_projection.json').read_text())
    nominee = json.loads((root / 'nomination.json').read_text())['nominee']
    report = dict(nominee=nominee, source=digest(source), release=digest(root / 'release.json'),
                  original_scores=digest(root / 'scores.json'), sites={})
    for site in ('swiss', 'dundee'):
        measured = root / (site + '_truth.npz')
        if digest(measured) != truth[site]['output_sha256']:
            raise ValueError('Different physical target projection')
        with np.load(root / 'features' / (site + '.npz')) as f:
            held = ~f['anchor']
            ids, genes, covered = (f[k][held] for k in ('ids', 'group', 'eligible'))
        with np.load(measured) as f:
            by_id = dict(zip(f['ids'], range(len(f['ids'])), strict=True))
            if len(by_id) != len(f['ids']):
                raise ValueError('Duplicate physical source identifiers')
            samples = f['physical'] != ''
            names = f['physical'][samples].tolist()
            if names != truth[site]['physical'] or np.isfinite(f['late'][:, ~samples]).any():
                raise ValueError('Unexpected physical sample labels or populated padding')
            observed = f['late'][[by_id[x] for x in ids]][:, samples]
        packet = stage / (site + '_packet.npz')
        with np.load(root / 'forecasts' / (site + '.npz')) as f:
            np.testing.assert_array_equal(f['ids'], ids)
            np.savez_compressed(packet, genes=genes, covered=covered, observed=observed, names=f['names'],
                                forecasts=f['values'], nominee=nominee)
        output = json.loads(remote(adapter, source.read_text(), packet.read_bytes()))
        max_error = 0.
        for scope, summary in output.items():
            fixed = expected[site + '/' + scope]['scores']
            values = summary['original_method_mae']
            if set(fixed) != set(values):
                raise ValueError('Different official competitor roster')
            max_error = max(max_error, max(abs(value - fixed[k]['mae']) for k, value in values.items()))
        if max_error > 2e-12:
            raise ValueError('Failed to reproduce the original absolute errors')
        report['sites'][site] = dict(physical=names, ordinal_order='zero based', packet=digest(packet),
                                     target=digest(measured), maximum_original_error_difference=max_error, scopes=output)
        save_json(stage / (site + '_verification.json'), report['sites'][site])
    save_json(stage / 'verified.json', report)


if __name__ == '__main__':
    review(Path(sys.argv[1]), Path(sys.argv[2]))
