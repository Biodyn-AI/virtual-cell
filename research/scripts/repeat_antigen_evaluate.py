"""Paired development check on the previously scored XVIR and NIH recordings."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_antigen import MarkerEstimator
from scripts.repeat_panel_scores import load_forecast
from scripts.repeat_surface_capture import CaptureEstimator
from scripts.repeat_surface_predict import inputs
from scripts.repeat_surface_score import loss_table, intervals


def augmented(field):
    expanded = field.copy()
    for variant in ('joint','marker'):
        expanded[variant] = (field['stable_'+variant]+field['spectrum_'+variant])/2
        expanded[variant+'_consensus'] = (expanded[variant]+field['consensus'])/2
    return expanded


def compare(values,old,names,draws,minimum=None):
    if minimum is None:
        minimum = (draws@old).min(1)
    mean = old.mean(0)
    best = mean.argmin()
    gain = mean[best]-np.mean(values)
    difference = minimum-draws@values
    return dict(loss=float(np.mean(values)),winner=names[best],rival_loss=float(mean[best]),
                rank=1+int(np.sum(mean<np.mean(values))),gain=float(gain),
                percent=float(100*gain/mean[best]),**intervals(difference,two_sites=True),
                percent_uncertainty=intervals(100*difference/minimum,two_sites=True))


def summarize(rows,old,names):
    n = len(rows)
    draws = np.random.default_rng(308).multinomial(n,np.full(n,1/n),16384)/n
    minimum = np.minimum.reduce([(draws@old[:,j:j+128]).min(1) for j in range(0,len(names),128)])
    losses = {k:np.array([r[k] for r in rows]) for k in rows[0]}
    if not np.allclose(old[:,names.index('consensus')],losses['consensus'],atol=1.e-11,rtol=0.):
        raise ValueError('Historical scores disagree')
    report = dict(losses={k:v.tolist() for k,v in losses.items()},ablation={},previous={},field={})
    for key,v in losses.items():
        if key=='consensus':
            continue
        if 'marker' in key:
            rival = key.replace('marker','joint')
            report['ablation'][key] = compare(v,losses[rival][:,None],[rival],draws)
        report['previous'][key] = compare(v,losses['consensus'][:,None],['consensus'],draws)
        report['field'][key] = compare(v,old,names,draws,minimum)
    return report


def models(folder):
    networks,hashes = {},{}
    for mode in ('stable','spectrum'):
        for variant in ('joint','marker'):
            key = mode+'_'+variant
            path = folder/(key+'.pt')
            hashes[key] = sha256(path.read_bytes()).hexdigest()
            if path.with_suffix('.sha256').read_text().split()!=[hashes[key],path.name]:
                raise ValueError('Mismatched training checkpoint')
            joint = CaptureEstimator('mixture')
            model = MarkerEstimator(joint) if variant=='marker' else joint
            model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            networks[key] = model.eval()
    return networks,hashes


@torch.inference_mode()
def measure(folder,history):
    networks,hashes = models(folder)
    check = json.loads((history/'expanded_replay.json').read_bytes())
    raw = Path('results/repeat_panel_scores.json.gz').read_bytes()
    extra = Path('results/repeat_panel_pair_stress.json.gz').read_bytes()
    if (sha256(raw).hexdigest()!=check['primary_sha256']
            or sha256(extra).hexdigest()!=check['stress_sha256']):
        raise ValueError('Require replayed historical scores')
    primary = json.loads(gzip.decompress(raw))
    expanded = json.loads(gzip.decompress(extra))
    report = dict(seed=308,draws=16384,hashes=hashes,sites={})
    for site,n in [('Xvir',24),('NIH',17)]:
        source = primary['sites'][site]
        extra = expanded['sites'][site]
        bank = json.loads((history/(site+'_bank.json')).read_bytes())
        if (len(source['donors'])!=n or source['donors']!=extra['donors']
                or sorted(source['donors'])!=sorted(bank['entries'])):
            raise ValueError('Historical roster differs')
        rows = []
        for donor in source['donors']:
            path = history/'calibration'/(donor+'.npz')
            ids,forecasts = load_forecast(history,path,bank)
            distributions = {'consensus':forecasts[bank['methods'].index('consensus')].copy()}
            del forecasts
            with np.load(path) as sample, np.load(history/'outcomes'/path.name) as measured:
                np.testing.assert_array_equal(measured['ids'],ids)
                ref,query = inputs(sample)
                for key,net in networks.items():
                    distributions[key] = net(ref,query)[0].numpy()
                field = augmented(distributions)
                score = loss_table(np.stack(list(field.values())),measured['y'])[:len(field)]
                rows.append(dict(zip(field,score.tolist(),strict=True)))
        names = source['methods']+extra['added']
        if len(names)!=10221:
            raise ValueError('Incorrect historical field')
        old = np.column_stack((source['scores'],extra['additional_scores']))
        report['sites'][site] = dict(donors=source['donors'],**summarize(rows,old,names))
        print('Reproduced original scores for',site,n,flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('history',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    raw = json.dumps(measure(args.folder,args.history),allow_nan=False,indent=2)+'\n'
    if args.output.exists() and args.output.read_text()!=raw:
        raise ValueError('Results changed')
    if not args.output.exists():
        args.output.write_text(raw)
