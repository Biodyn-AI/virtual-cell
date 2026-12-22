"""Seal test prediction columns, identities and declared comparison rules before evaluation."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
from scripts.repeat_live_division_score import sha


def merge(folder, base, output):
    with np.load(folder/base) as bank, np.load(folder/'query.npz') as query:
        names = bank['names'].tolist()
        field, key = query['field'], query['key']
        np.testing.assert_equal(bank['field'], field)
        np.testing.assert_equal(bank['key'], key)
        values = [bank['prob']]
        for model in ('tabicl','tabdpt'):
            with np.load(folder/(model+'.npz')) as public:
                np.testing.assert_equal(public['key'],key)
                np.testing.assert_equal(public['field'],field)
                if base == 'small.npz':
                    np.testing.assert_equal(public['contexts'],bank['contexts'])
                names.append(model)
                values.append(public['prob'])
    predictions = np.column_stack(values)
    assert np.all((0 <= predictions)&(predictions <= 1))
    assert len(set(names)) == len(names)
    with (folder/output).open('xb') as stream:
        np.savez_compressed(stream, field=field, key=key, names=names, prob=predictions)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--clock',action='store_true',help='Use the fixed 72–92 h follow-up protocol')
    options = cli.parse_args()
    root = options.root
    dest = root/'code'
    dest.mkdir(exist_ok=True)
    records = list(Path('scripts').glob('repeat_live_division*.py'))
    records.extend([Path('tests/test_repeat_live_division.py'),Path('docs/repeat_division_live_history_plan.md')])
    if options.clock:
        records.extend(Path('scripts').glob('repeat_live_clock*.py'))
        records.extend([Path('tests/test_repeat_live_clock.py'),Path('docs/repeat_division_live_clock_plan.md')])
    for path in records:
        shutil.copyfile(path,dest/path.name)
    files = list(dest.glob('*'))
    for site in ('Clemson20','Clemson10','Granada'):
        folder = root/site
        receipt = root/('granada_panels.json' if site=='Granada' else 'clemson_panels.json')
        for name, digest in json.loads(receipt.read_text())[site].items():
            if sha(folder/name) != digest:
                raise ValueError(f'Native panel mismatch at {site}/{name}')
        merge(folder,'candidate.npz','frozen.npz')
        merge(folder,'small.npz','frozen_small.npz')
        files.extend(folder.glob('*.npz'))
    report = dict(utc=datetime.now(timezone.utc).isoformat(), candidate='local_phase',
                  files={str(p.relative_to(root)):sha(p) for p in files})
    if options.clock:
        report.update(candidate='adaptive_phase', serial=204)
    with (root/'freeze.json').open('x') as out:
        json.dump(report,out,indent=2)
