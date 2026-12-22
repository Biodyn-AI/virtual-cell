"""Predict three-beat native human ventricular action-potential and calcium-duration changes."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from human_coupling_v3 import CHANNELS, channel_blocks, simulate


def compile_native(folder):
    extension='dylib' if sys.platform=='darwin' else 'so'
    target=folder/('libtworld.'+extension)
    command=['cc','-O2','-fPIC','-shared',str(folder/'model.c'),'-o',str(target),'-lm']
    if sys.platform=='darwin':
        xcode=Path('/Applications/Xcode.app/Contents/Developer');sdk=xcode/'Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk'
        if sdk.is_dir():command[1:1]=['-isysroot',str(sdk),'-B'+str(xcode/'Toolchains/XcodeDefault.xctoolchain/usr/bin')]
    subprocess.run(command,check=True)


def forecast(folder,potencies,drug,concentrations):
    if any(not np.isfinite(v) or v<0 for v in concentrations):raise ValueError('Nonnegative finite micromolar doses required')
    native=folder/'tworld';fit=json.loads((folder/'fitted.json').read_text());base=simulate(native,np.zeros(7),'full');rows=[]
    with potencies.open() as stream:matching=[r for r in csv.DictReader(stream) if r['drug'].casefold()==drug.casefold()]
    if len(matching)!=1:raise ValueError('Expected exactly one channel-parameter row for '+drug)
    for dose in concentrations:
        blocks=channel_blocks(matching[0],dose);full=simulate(native,blocks,'full');record={}
        for mode,source in (('native_apd90_change_ms','apd90_ms'),('native_calcium_duration_change_ms','cad90_ms')):
            record[mode]=full[source]-base[source] if full['capture'] and full['repolarized'] and full[source] is not None else None
        delta=record['native_apd90_change_ms'] or 0.;z=np.append(blocks,delta/base['apd90_ms'])
        rows.append(dict(drug=drug,micromolar=dose,channel_blocks=dict(zip(CHANNELS,blocks.tolist())),**record,
                         predicted_assay_change_ms=float(z@fit['joint_coefficients_ms']),
                         signed_balance_assay_change_ms=float((blocks[0]-blocks[1]-blocks[2])*fit['balance_coefficient_ms']),
                         has_completed_beat=bool(full['capture'] and full['repolarized'])))
    return dict(model='T-World adult ventricular cell',protocol='1 Hz, third paced beat',vehicle=base,predictions=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='operation',required=True)
    c=sub.add_parser('compile');c.add_argument('installation',type=Path);q=sub.add_parser('predict');q.add_argument('installation',type=Path);q.add_argument('potencies',type=Path);q.add_argument('drug');q.add_argument('concentrations',type=float,nargs='+');q.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.operation=='compile':compile_native(a.installation/'tworld')
    else:
        result=json.dumps(forecast(a.installation,a.potencies,a.drug,a.concentrations),indent=2,allow_nan=False)+'\n'
        if a.out:a.out.write_text(result)
        else:print(result,end='')
