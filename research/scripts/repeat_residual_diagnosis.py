"""Separate specimen-average error from centered cell-level error after a verified replay."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.repeat_expanded_check import WEIGHTS, WEIGHT_HASH
from scripts.repeat_panel_scores import load_forecast
from scripts.repeat_surface_score import GRID, WIDTHS, intervals


def components(cdf,y):
    """Split each squared residual into the mean and variance across query cells."""
    residual = cdf.astype(float)-(y[...,None]<=GRID[:-1])
    mean = residual.mean(0)
    total = np.square(residual).mean(0)@WIDTHS
    shift = np.square(mean)@WIDTHS
    centered = np.square(residual-mean).mean(0)@WIDTHS
    np.testing.assert_allclose(total,shift+centered,rtol=0.,atol=1.e-12)
    return np.stack([total,shift,centered])


def resolve(name,bank,weights):
    if '+' not in name:
        return bank[name]
    key = name.removeprefix('uk:')
    a,b = key.split('+')
    w = weights[key] if name.startswith('uk:') else .5
    return (1-w)*bank[a].astype(float)+w*bank[b].astype(float)


def report_pair(changes,markers,seed):
    """Hold the observed rival fixed throughout. Intervals are descriptive."""
    np.testing.assert_allclose(changes[:,0],changes[:,1:].sum(1),rtol=0.,atol=2.e-12)
    n = len(changes)
    draws = np.random.default_rng(seed).multinomial(n,np.full(n,1/n),65536)/n
    summary = {}
    for j,key in enumerate(['all',*markers]):
        gains = changes[:,:,j-1] if j else changes.mean(2)
        summary[key] = {label:dict(gain=float(g.mean()),improved=int((g>0).sum()),
                                  **intervals(draws@g,two_sites=True))
                        for label,g in zip(('total','shift','centered'),gains.T,strict=True)}
    return summary


def diagnose(root,archive):
    replay = json.loads((root/'replay.json').read_bytes())
    digest = sha256(archive).hexdigest()
    if replay['score_sha256']!=digest or sha256(WEIGHTS.read_bytes()).hexdigest()!=WEIGHT_HASH:
        raise ValueError('Require previously replayed frozen scores and locked UK weights')
    report = json.loads(gzip.decompress(archive))
    weights = json.loads(WEIGHTS.read_bytes())['second_weight']
    protocol = report['protocol']
    previous = {211:['starting_mean','consensus'],212:['marker_start','population']}[protocol]
    diagnostics = {}
    for site,study in report['sites'].items():
        source = site.removesuffix('_all')
        raw = (root/(source+'_bank.json')).read_bytes()
        if sha256(raw).hexdigest()!=replay['sites'][site]['bank_sha256']:
            raise ValueError('Changed forecast bank')
        bank = json.loads(raw)
        winner = study['primary']['winner']
        alternatives = list(dict.fromkeys([winner,*previous,study['conventional']['winner']]))
        keys = [*alternatives,report['nominee']]
        indices = [study['methods'].index(k) for k in keys]
        rows = []
        for j,token in enumerate(study['donors']):
            path = root/'calibration'/(token+'.npz')
            ids,cdf = load_forecast(root,path,bank)
            with np.load(root/'outcomes'/path.name) as measured:
                np.testing.assert_array_equal(ids,measured['ids'])
                y = measured['y']
            predictions = dict(zip(bank['methods'],cdf,strict=True))
            values = np.stack([components(resolve(k,predictions,weights),y) for k in keys])
            expected = np.asarray(study['marker_scores'][j])[:,indices]
            np.testing.assert_allclose(values[:,0].T,expected,rtol=0.,atol=1.e-11)
            rows.append(values[:-1]-values[-1])
            del cdf,predictions
        changes = np.stack(rows)
        contrasts = {name:report_pair(changes[:,i],report['markers'],protocol)
                     for i,name in enumerate(alternatives)}
        diagnostics[site] = dict(donors=len(rows),fixed_winner=winner,contrasts=contrasts)
        print(site,len(rows),flush=True)
    return dict(exploratory=True,protocol=protocol,score_sha256=digest,sites=diagnostics)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('archive',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    text = json.dumps(diagnose(args.root,args.archive.read_bytes()),indent=2,allow_nan=False)+'\n'
    if not args.output.exists():
        with args.output.open('x') as out:
            out.write(text)
    elif args.output.read_text()!=text:
        raise ValueError('Existing diagnostic differs')
