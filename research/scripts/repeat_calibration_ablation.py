"""Remove and refit groups of calibration terms on historical studies, before projection."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.repeat_antibody import fit
from scripts.repeat_antibody_fit import SOURCES
from scripts.repeat_surface_data import TARGETS
from scripts.repeat_surface_fusion import fit_residual
from scripts.repeat_surface_score import intervals


def ablate(names,groups,held):
    if held not in groups:
        raise ValueError('Unrecognized historical site')
    others = {s:g for s,g in groups.items() if s!=held}
    full = fit(names,others)
    gram = np.mean([rows.mean(0) for rows in others.values()],0)
    shared = fit_residual(names,gram.mean(0),.0002)
    variants = dict(full=full,shared={k:[v]*7 for k,v in shared.items()})
    for key,excluded in [('no_neighbors',{'visible','predicted','both'}),
                         ('no_residual',{'visible','predicted','both','bias'}),
                         ('no_thinning',{'thinning'})]:
        keep = [i for i,k in enumerate(names) if k.partition('_')[0] not in excluded]
        columns = [*keep,len(names)]
        # Refit on the smaller moment matrices, retaining the final truth residual.
        reduced = {s:g[...,columns,:][...,columns] for s,g in others.items()}
        variants[key] = fit([names[i] for i in keep],reduced)
    return variants


def losses(gram,names,coefficients):
    weights = np.array([coefficients.get(k,[0.]*7) for k in names])
    vector = np.vstack((-weights,np.ones(7))).T
    return np.einsum('mi,nmij,mj->nm',vector,gram,vector)


def compare(full,alternative):
    n = len(full)
    draws = np.random.default_rng(311).multinomial(n,np.full(n,1/n),16384)/n
    summary = {}
    for j,key in enumerate(('all',*TARGETS)):
        a,b = [(v[:,j-1] if j else v.mean(1)) for v in (full,alternative)]
        gains = b-a
        summary[key] = dict(gain=float(gains.mean()),percent=float(100*gains.mean()/b.mean()),
                            donors_improved=int((gains>0).sum()),**intervals(draws@gains,two_sites=True),
                            percent_uncertainty=intervals(100*(draws@gains)/(draws@b),two_sites=True))
    return summary


def evaluate(folder):
    spec = Path('results/repeat_antibody_fit.json').read_bytes()
    record = json.loads(spec)
    names = record['names']
    report = dict(exploratory=True,projected=False,fit_sha256=sha256(spec).hexdigest(),sites={})
    groups = {}
    for number,sources in SOURCES.items():
        path = folder/f'gram{number}.npz'
        if sha256(path.read_bytes()).hexdigest()!=record['sources'][str(number)]['moments_sha256']:
            raise ValueError('Historical measurements changed')
        with np.load(path) as arrays:
            groups.update({site:arrays[site] for site in sources})
    for site,gram in groups.items():
        variants = ablate(names,groups,site)
        scores = {k:losses(gram,names,weights) for k,weights in variants.items()}
        scores['uncorrected'] = gram[..., -1,-1]
        full = scores.pop('full')
        stored = record['diagnostics'][site]['exclude_site']['losses']
        np.testing.assert_allclose(full.mean(1),stored,atol=1.e-12,rtol=0.)
        report['sites'][site] = {key:compare(full,other) for key,other in scores.items()}
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    text = json.dumps(evaluate(args.folder),indent=2,allow_nan=False)+'\n'
    if not args.output.exists():
        with args.output.open('x') as out:
            out.write(text)
    elif args.output.read_text()!=text:
        raise ValueError('Changed historical comparison')
