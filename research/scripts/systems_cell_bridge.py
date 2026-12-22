"""Evaluate protein-dependent capacity indices without treating them as metabolic flux."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.systems_cell_issue import digest, REPO
from vhcell.systems_metabolic import load_model

ISSUE = 'ad6cf3144c75ec3ae899c102ecf7654a318fcce2c24c7b737813756d1366bdd3'
METABOLIC = '0325b9dbd222fbc461aa652c576f03f7ef61dd1ed8cd7ff3e46925e345a05ed6'


def translate(model, curve):
    genes, minutes, protein = (curve[k] for k in ('genes','minutes','protein'))
    if (len(set(genes)) != len(genes) or not len(minutes) or minutes[0] != 0
            or np.any(np.diff(minutes) <= 0) or not np.isfinite(minutes).all()
            or protein.shape != (len(minutes),len(genes)) or not np.isfinite(protein).all()
            or protein[0].any()):
        raise ValueError('Misaligned or unnormalized proteins')
    linked = sorted(set(genes) & model.symbols)
    index = dict(zip(genes,range(len(genes)),strict=True))
    profiles = [{name:float(row[index[name]]) for name in linked} for row in protein]
    curves = {}
    for rule in ('mean','max'):
        values = np.stack([model.capacity_folds(p, alternative=rule) for p in profiles])
        if (values.shape != (len(minutes),len(model.reaction_ids)) or values.min() <= 0
                or not np.isfinite(values).all() or np.any(values[0]!=1.)):
            raise ArithmeticError('Unverified capacity trajectory')
        curves[rule] = values
    changes = np.log2(curves['mean'])
    return curves, dict(matched=len(linked), changed=(abs(changes)>.001).sum(1).tolist(),
                        above_one_percent=(abs(curves['mean']-1.)>.01).sum(1).tolist(),
                        max_rule_difference=float(abs(curves['mean']-curves['max']).max()))


def bridge(folder, metabolic):
    issued = folder/'issued'
    if (digest(issued/'issued.json') != ISSUE or digest(metabolic/'SHA256SUMS') != METABOLIC
            or digest(REPO/'src/vhcell/systems_metabolic.py') != 'c46a3d6f9622ea21c167a4be3dc67a7b14e7da760eb5305f2c8e5782fc10de5e'):
        raise ValueError('Wrong signaling or metabolic model')
    manifest = json.loads((issued/'issued.json').read_bytes())
    for name,pin in manifest['files'].items():
        if digest(issued/name) != pin:
            raise ValueError(name)
    out = folder/'capacity'
    out.mkdir()
    report = dict(issued=ISSUE, metabolic=METABOLIC, minutes=manifest['minutes'], profiles={}, files={})
    for context in ('mcf10a','human'):
        model = load_model(metabolic/'sources', context=context)
        results = report['profiles'][context] = {}
        for mode in manifest['modes']:
            with np.load(issued/(mode+'.npz')) as curve:
                np.testing.assert_array_equal(curve['minutes'], manifest['minutes'])
                profiles, summary = translate(model,curve)
            if mode == 'zero' and any(np.any(a!=1.) for a in profiles.values()):
                raise ArithmeticError('Spurious capacity change in the control')
            path = out/(context+'_'+mode+'.npz')
            with path.open('xb') as f:
                np.savez_compressed(f, reaction=model.reaction_ids, minutes=manifest['minutes'], **profiles)
            with np.load(path) as check:
                for k,v in profiles.items():
                    np.testing.assert_array_equal(check[k], v)
            report['files'][path.name] = digest(path)
            results[mode] = summary
        print(context,len(model.reaction_ids),results['full'],flush=True)
    with (out/'report.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print('Capacity',digest(out/'report.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('metabolic',type=Path)
    args = parser.parse_args()
    bridge(args.folder,args.metabolic)
