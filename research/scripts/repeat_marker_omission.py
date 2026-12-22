"""Test whether masking a problematic input on paired cells predicts a benefit on other cells."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_sparse_calibration import crossfit, sparse
from scripts.repeat_sparse_evaluate import arrays
from scripts.repeat_sparse_issue import load_state, read
from scripts.repeat_sparse_keys import INPUTS, TARGETS
from scripts.repeat_sparse_score import read_panel
from scripts.repeat_surface_fusion import project
from scripts.repeat_surface_score import GRID, WIDTHS, envelope


def mask(ref,query,column):
    if not 0<=column<len(INPUTS):
        raise ValueError('Only a visible input may be masked')
    a,b = ref.clone(),query.clone()
    a[:,:,column] = b[:,:,column] = 0
    return a,b


def select(full,errors,reduced):
    """Take a conservative step toward at most one masked forecast per target."""
    delta = np.subtract(reduced,full,dtype=float)
    alignment = (delta*errors)@WIDTHS
    energy = ((delta**2)@WIDTHS).mean(1)
    # This one-standard-error penalty is shrinkage, not a significance test.
    lower = alignment.mean(1)-alignment.std(1,ddof=1)/np.sqrt(len(full))
    step = (lower/energy.clip(1.e-12)).clip(0,1)
    reduction = 2*step*lower-step**2*energy
    winners = np.argmax(reduction,axis=0)
    return step*(np.arange(len(reduced))[:,None]==winners)


def combine(full,reduced,weights):
    if weights.shape!=(len(reduced),full.shape[1]) or not (weights.min()>=0 and weights.sum(0).max()<=1):
        raise ValueError('Invalid mixture weights')
    return full*(1-weights.sum(0))[None,:,None]+np.einsum('kt,kntg->ntg',weights,reduced)


@torch.inference_mode()
def issue(models,sample):
    ref,q = arrays(sample)
    base,errors = crossfit(models,ref)
    def predict(x,u):
        return torch.stack([sparse(model,x,u) for model in models]).mean(0)[0].numpy()
    paired,query = [],[]
    for k in range(len(INPUTS)):
        x,u = mask(ref,q,k)
        paired.append(crossfit(models,x)[0])
        query.append(predict(x,u))
    step = select(base,errors,np.stack(paired))
    reduced = np.stack(query)
    full = predict(ref,q)
    return full,reduced,combine(full,reduced,step),step


def update(corrected,full,changed):
    # Only replace the 75% student contribution, keeping the earlier fitted residual fixed.
    return project(corrected+.75*(changed-full))


def summarize(archive):
    names = ['student','sparse',*['without_'+k for k in INPUTS],'selected','updated']
    marker = np.asarray(archive['losses'])
    loss = marker.mean(2)
    point = np.asarray(archive['best_loss'])
    def test(values,labels):
        return envelope(values,labels,len(labels)-1,draws=16384,seed=218,two_sites=True)
    stats = {k:test(loss[:,[0,j]],['student',k]) for j,k in enumerate(names[2:-1],start=2)}
    # Select among the full student and seven individual omissions, never the fitted controls.
    options = marker[:,[0,*range(2,2+len(INPUTS))]]
    hindsight = options.min(1).mean(1)
    for label,denominator in [('sparse',loss[:,1]),('prior_winner',point)]:
        for key,estimate in [('selected',loss[:,-2]),('updated',loss[:,-1]),('hindsight',hindsight)]:
            stats[key+'_vs_'+label] = test(np.c_[denominator,estimate],[label,key])
    stats['hindsight_vs_student'] = test(np.c_[loss[:,0],hindsight],['student','hindsight'])
    return dict(**archive,methods=names,contrasts=stats)


def run(root):
    torch.set_num_threads(1)
    path = Path('results/repeat_sparse_scores.json.gz')
    digest = sha256(path.read_bytes()).hexdigest()
    replay = json.loads((root/'replay.json').read_bytes())
    if replay['protocol']!=213 or digest!=replay['score_sha256']:
        raise ValueError('Require the original, replayed seven-input task')
    with gzip.open(path) as stream:
        report = json.load(stream)
    networks,_ = load_state(root/'weights',benchmarks=False)
    students = list(networks[1].values())
    output = {}
    for site,entry in report['sites'].items():
        raw = (root/(site+'_bank.json')).read_bytes()
        if sha256(raw).hexdigest()!=replay['sites'][site]['bank_sha256']:
            raise ValueError('Changed original predictions')
        bank = json.loads(raw)
        winner = entry['primary']['winner']
        rows = dict(donors=entry['donors'],winner=winner,losses=[],steps=[],best_loss=[])
        for j,token in enumerate(entry['donors']):
            path = root/'calibration'/(token+'.npz')
            full,reduced,adjusted,step = issue(students,read(path))
            cdf,y = read_panel(root,path,bank)
            original = cdf[bank['methods'].index('student')]
            np.testing.assert_allclose(full,original,atol=2.e-7,rtol=0.)
            corrected = cdf[bank['methods'].index('sparse')]
            truth = y[...,None]<=GRID[:-1]
            def score(v):
                return ((np.subtract(v,truth,dtype=float)**2)@WIDTHS).mean(0)
            updated = update(corrected,full,adjusted)
            losses = np.stack([score(v) for v in (original,corrected,*reduced,adjusted,updated)])
            expected = np.asarray(entry['marker_scores'][j])[:,[entry['methods'].index('student'),-1]]
            np.testing.assert_allclose(losses[:2].T,expected,rtol=0.,atol=1.e-12)
            rows['losses'].append(losses.tolist())
            rows['steps'].append(step.tolist())
            rows['best_loss'].append(entry['scores'][j][entry['methods'].index(winner)])
            del original,corrected,cdf
            print(site,j+1,flush=True)
        output[site] = summarize(rows)
    return dict(exploratory=True,source=digest,inputs=INPUTS,targets=TARGETS,sites=output)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    audit = run(args.history)
    with args.output.open('x') as out:
        json.dump(audit,out,allow_nan=False)
        out.write('\n')
