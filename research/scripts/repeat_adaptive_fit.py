"""Learn per-cell combinations from replayed 213 predictions. No receiving data enter this fit."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax

from scripts import repeat_adaptive_panel as model
from scripts.repeat_sparse_score import read_panel
from scripts.repeat_surface_score import envelope


def balance(sites,pools,omit=None):
    active = np.ones(len(sites),dtype=bool)
    if omit:
        site,pool = omit
        active[sites==site if pool is None else (sites==site)&(pools==pool)] = False
        if active.all() or not active.any():
            raise ValueError('Invalid omitted cohort')
    w = np.zeros(len(sites))
    for label in np.unique(sites[active]):
        rows = (sites==label)&active
        w[rows] = 1/rows.sum()
    return w/w.sum()


def train(z,gram,weight):
    use = weight>0
    count = z.shape[1]*z.shape[2]
    design = z[use].reshape(-1,z.shape[-1])
    errors = gram[use].reshape(-1,*gram.shape[-2:])
    mass = np.repeat(weight[use]/count,count)
    return {name:model.fit(design,errors,mass,name) for name in model.COLUMNS}


def development(root):
    path = Path('results/repeat_sparse_scores.json.gz')
    digest = sha256(path.read_bytes()).hexdigest()
    recovery = json.loads(Path('results/repeat_sparse_recovery.json').read_bytes())
    if (recovery['outputs_sha256'][str(path)]!=digest or
            json.loads((root/'replay.json').read_bytes())['score_sha256']!=digest):
        raise ValueError('Require replayed Stanford and Berlin scores')
    with gzip.open(path) as stream:
        report = json.load(stream)
    sites,pools,design,errors = [],[],[],[]
    for site,row in report['sites'].items():
        manifest = (root/(site+'_bank.json')).read_bytes()
        if sha256(manifest).hexdigest()!=report['authorization']['banks'][site]:
            raise ValueError('Changed forecast bank')
        bank = json.loads(manifest)
        experts = [bank['methods'].index(k) for k in model.EXPERTS]
        for j,token in enumerate(row['donors']):
            path = root/'calibration'/(token+'.npz')
            forecasts,target = read_panel(root,path,bank)
            chosen = forecasts[experts]
            del forecasts
            with np.load(path) as ref:
                design.append(model.features(ref['x'],ref['y'],ref['query'],chosen))
            gram = model.moments(chosen,target)
            # Check every marker and expert against the independently replayed archive.
            expected = np.array(row['marker_scores'][j])[:,[row['methods'].index(k) for k in model.EXPERTS]]
            np.testing.assert_allclose(gram.mean(0).diagonal(axis1=-2,axis2=-1),expected,atol=2.e-12,rtol=0.)
            errors.append(gram)
            sites.append(site)
            pools.append(row['pools'][j])
        print(site,len(row['donors']),'verified',flush=True)
    return report,digest,np.array(sites),np.array(pools),np.stack(design),np.stack(errors)


def assess(row,additional):
    names = row['methods']+list(model.COLUMNS)
    scores = np.column_stack((row['scores'],additional))
    output = dict(scores=additional.tolist(),donors=row['donors'])
    for key in ['field','sparse','fixed','common','sparsity']:
        cols = list(range(len(names))) if key=='field' else [names.index(key),len(names)-1]
        output[key] = envelope(scores[:,cols],[names[i] for i in cols],len(cols)-1,draws=16384,
                               seed=217,two_sites=True,alpha=.05/(217*218))
    return output


def run(root):
    report,digest,sites,pools,z,gram = development(root)
    fits = train(z,gram,balance(sites,pools))
    print('Deployment fitted',flush=True)
    record = dict(experts=list(model.EXPERTS),source=digest,fits=fits,development={})
    for mode in ('study','group'):
        scores = np.full((len(z),len(model.COLUMNS)),np.nan)
        for site in np.unique(sites):
            for pool in ([None] if mode=='study' else np.unique(pools[sites==site])):
                weight = balance(sites,pools,(site,pool))
                selected = weight==0
                local = train(z,gram,weight)
                for j,coef in enumerate(local.values()):
                    probs = softmax(z[selected,...,:len(coef)]@coef,axis=-1)
                    loss = np.einsum('...i,...ij,...j->...',probs,gram[selected],probs)
                    scores[selected,j] = loss.mean((1,2))
                print('Omitted',site,pool,flush=True)
        record['development'][mode] = {k:assess(row,scores[sites==k]) for k,row in report['sites'].items()}
    return record


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    fitted = run(args.history)
    with args.output.open('x') as out:
        json.dump(fitted,out,indent=2,allow_nan=False)
        out.write('\n')
