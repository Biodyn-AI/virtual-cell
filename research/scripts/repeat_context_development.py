"""Evaluate the context branch on opened UK panels, withholding one training site at a time."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_context_net import contextual
from scripts.repeat_panel_consensus import combine, models, predict
from scripts.repeat_panel_fit import HISTORY, read
from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_confirmation import roster
from scripts.repeat_surface_fusion import error_gram, fit_residual, simplex
from scripts.repeat_surface_predict import inputs
from scripts.repeat_surface_score import intervals


def transfer(grams, target):
    """Treat the other historical site as the only calibration site for the mixture."""
    if len(grams) != 2 or target not in grams:
        raise ValueError('Need two separate historical studies')
    other = next(key for key in grams if key != target)
    weights = simplex(grams[other].mean(0))
    return weights, (grams[target] @ weights) @ weights


def comparisons(field, nominee):
    """Retrospective fixed contrasts, unadjusted for multiplicity or model selection."""
    score = field[nominee]
    n = len(score)
    draws = np.random.default_rng(411).multinomial(n, np.full(n,1/n), 16384) / n
    contrasts = {}
    for key, rival in field.items():
        if key == nominee:
            continue
        gain = rival-score
        contrasts[key] = dict(gain=float(gain.mean()), percent=float(100*gain.mean()/rival.mean()),
                              donors_improved=int(np.sum(gain>0)), **intervals(draws@gain,two_sites=True))
    return contrasts


@torch.inference_mode()
def context(net, sample):
    reference, query = inputs(sample)
    full = net(reference,query)[0].numpy()
    short = torch.cat([net(reference,x) for x in query.split(32,dim=1)],1)[0].numpy()
    return full,short


def measure(history, training, folder, site):
    other = next(key for key in HISTORY if key != site)
    path = folder/f'context_{site}.pt'
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != (folder/f'{site}.sha256').read_text().split()[0]:
        raise ValueError('Context checkpoint mismatch')
    model = contextual(CaptureEstimator(head='mixture'))
    model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    model.eval()
    spec = json.loads(Path('results/repeat_panel_consensus.json').read_bytes())
    nets = models(training,site,spec['hashes'])
    with np.load(training/f'{other}_calibration.npz') as source:
        if not all(name.startswith(other+'-') for name in source['donors']):
            raise ValueError('Mixed coefficient training sites')
        weights = fit_residual(source['keys'].tolist(),source['grams'].mean(0),.0002)
    files,_ = roster(history,site)
    assert len(files) == HISTORY[site]
    grams = []
    for path in files:
        sample, field, y = read(history,path)
        field.update(predict(nets,sample))
        field['consensus_opposite'] = combine(field,sample['query'],weights)
        field['context'],field['short_context'] = context(model,sample)
        grams.append(error_gram(np.stack(list(field.values())),y))
        if len(grams)%10 == 0:
            print(site,len(grams),flush=True)
    dest = folder/f'{site}_errors.npz'
    packet = dict(donors=[p.stem for p in files],names=list(field),grams=grams,model_sha256=sha)
    if dest.exists():
        with np.load(dest) as bank:
            for name,array in packet.items():
                np.testing.assert_array_equal(bank[name],array)
    else:
        np.savez_compressed(dest,**packet)


def review(folder):
    grams, report = {}, {}
    labels = None
    for site,n in HISTORY.items():
        with np.load(folder/f'{site}_errors.npz') as archive:
            grams[site] = archive['grams'].mean(1)
            names = archive['names'].tolist()
            if labels is None:
                labels = names
            if (names != labels or grams[site].shape != (n,len(names),len(names))
                    or not all(k.startswith(site+'-') for k in archive['donors'])):
                raise ValueError('Invalid historical forecast ordering')
            report[site] = dict(donors=archive['donors'].tolist(),checkpoint=archive['model_sha256'].item())
    for site,matrices in grams.items():
        weights,losses = transfer(grams,site)
        field = {name:matrices[:,i,i] for i,name in enumerate(labels)}
        i,j = labels.index('context'),labels.index('consensus_opposite')
        field['half_context'] = (matrices[:,i,i]+matrices[:,j,j]+2*matrices[:,i,j])/4
        field['transferred'] = losses
        report[site].update(losses={k:v.tolist() for k,v in field.items()},
                            means={k:float(v.mean()) for k,v in field.items()},
                            weights=dict(zip(labels,weights.tolist(),strict=True)),
                            fixed={k:comparisons(field,k) for k in ['context','half_context','transferred']})
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history',type=Path)
    cli.add_argument('training',type=Path)
    cli.add_argument('folder',type=Path)
    cli.add_argument('action',choices=[*HISTORY,'review'])
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.action == 'review':
        output = Path('results/repeat_context_development.json')
        record = review(args.folder)
        if output.exists():
            assert json.loads(output.read_text()) == record
        else:
            output.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    else:
        measure(args.history,args.training,args.folder,args.action)
