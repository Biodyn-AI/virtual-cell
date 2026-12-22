"""Recompute laboratory-transfer errors directly from archived assay columns."""
import argparse
import csv
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np


def audit(stream):
    maximum = 0.
    results = {}
    with zipfile.ZipFile(stream) as archive:
        saved = json.loads(archive.read('scores.json'))
        for source,target in [('broad','sanger'),('sanger','broad')]:
            with np.load(io.BytesIO(archive.read(source+'_frozen.npz'))) as forecasts:
                symbols = forecasts['symbols'].tolist()
                genes = set(symbols)
                with archive.open(target+'.csv') as raw:
                    table = csv.reader(io.TextIOWrapper(raw))
                    header = next(table)
                    positions = [header.index(cell) for cell in forecasts['cells']]
                    rows = {r[0]: [float(r[i]) for i in positions] for r in table if r[0] in genes}
                values = np.array([rows[g] for g in symbols]).T
                report = saved[source+'_to_'+target]
                if int(np.isfinite(values).sum()) != report['measured']:
                    raise ValueError('Different measured donor-target count')
                for name,p in zip(forecasts['methods'],forecasts['predictions']):
                    e = np.nanmean(np.abs(p-values),axis=1)
                    maximum = max(maximum, float(np.max(np.abs(e-report['methods'][name]['by_donor']))))
                results[source+'_to_'+target] = dict(donors=len(values), genes=len(symbols), methods=len(forecasts['methods']))
    if maximum > 1e-10:
        raise ValueError('Independent errors differ')
    return dict(comparisons=results,maximum_per_donor_mae_discrepancy=maximum)


def package(root,path):
    screen = root/'analyses/2026-11-30-fitness-transfer'
    study = root/'analyses/2026-12-05-pancrispr-physical'
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for lab in ('broad','sanger'):
            archive.write(screen/(lab+'.csv'),lab+'.csv')
            archive.write(study/(lab+'_frozen.npz'),lab+'_frozen.npz')
        archive.write(study/'scores.json','scores.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='mode', required=True)
    pack = subs.add_parser('package')
    pack.add_argument('root',type=Path)
    pack.add_argument('output',type=Path)
    subs.add_parser('verify')
    args = parser.parse_args()
    if args.mode == 'package':
        package(args.root,args.output)
    else:
        print(json.dumps(audit(io.BytesIO(sys.stdin.buffer.read())),indent=2))
