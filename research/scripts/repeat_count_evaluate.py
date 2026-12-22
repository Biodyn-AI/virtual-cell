"""Paired observation-model diagnostics only on independently replayed historical data."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_antigen_evaluate import compare
from scripts.repeat_count_observation import predictor
from scripts.repeat_panel_scores import load_forecast
from scripts.repeat_surface_predict import inputs
from scripts.repeat_surface_score import loss_table


MODES = ('stable','spectrum')
VARIANTS = ('direct','poisson')


def library(models,population):
    field = dict(models,population=population)
    for name in VARIANTS:
        field[name] = (models['stable_'+name]+models['spectrum_'+name])/2
        field[name+'_population'] = (field[name]+population)/2
    return field


def summarize(rows,old,names):
    n = len(rows)
    draws = np.random.default_rng(309).multinomial(n,np.full(n,1/n),16384)/n
    minimum = np.minimum.reduce([(draws@old[:,j:j+128]).min(1) for j in range(0,len(names),128)])
    losses = {k:np.asarray([row[k] for row in rows]) for k in rows[0]}
    if not np.allclose(old[:,names.index('population')],losses['population'],atol=1.e-11,rtol=0.):
        raise ValueError('Historical scores disagree')
    report = dict(losses={k:v.tolist() for k,v in losses.items()},ablation={},previous={},field={})
    for key,v in losses.items():
        if key=='population':
            continue
        if 'poisson' in key:
            rival = key.replace('poisson','direct')
            report['ablation'][key] = compare(v,losses[rival][:,None],[rival],draws)
        report['previous'][key] = compare(v,losses['population'][:,None],['population'],draws)
        report['field'][key] = compare(v,old,names,draws,minimum)
    return report


def load(folder):
    networks,hashes = {},{}
    for mode in MODES:
        path = folder/(mode+'.pt')
        hashes[mode] = sha256(path.read_bytes()).hexdigest()
        if path.with_suffix('.sha256').read_text().split()!=[hashes[mode],path.name]:
            raise ValueError('Mismatched training checkpoint')
        state = torch.load(path,weights_only=True,map_location='cpu')
        for variant in VARIANTS:
            model = predictor(variant=='poisson')
            model.load_state_dict(state[variant])
            networks[mode+'_'+variant] = model.eval()
    return networks,hashes


@torch.inference_mode()
def measure(folder,history):
    check = json.loads((history/'replay.json').read_bytes())
    raw = Path('results/repeat_reserve_scores.json.gz').read_bytes()
    if sha256(raw).hexdigest()!=check['score_sha256'] or check['protocol']!=211:
        raise ValueError('Require replayed historical scores')
    primary = json.loads(gzip.decompress(raw))
    networks,hashes = load(folder)
    report = dict(seed=309,draws=16384,hashes=hashes,source=check['score_sha256'],sites={})
    for site,n in [('Newcastle',54),('MGB',92)]:
        source = primary['sites'][site]
        bank_raw = (history/(site+'_bank.json')).read_bytes()
        if sha256(bank_raw).hexdigest()!=check['sites'][site]['bank_sha256']:
            raise ValueError('Changed historical bank')
        bank = json.loads(bank_raw)
        if (len(source['donors'])!=n or sorted(source['donors'])!=sorted(bank['entries'])
                or len(source['methods'])!=11796 or bank['methods'][-1]!='population'):
            raise ValueError('Wrong historical field')
        rows = []
        for donor in source['donors']:
            path = history/'calibration'/(donor+'.npz')
            ids,forecasts = load_forecast(history,path,bank)
            population = forecasts[-1].copy()
            del forecasts
            with np.load(path) as sample,np.load(history/'outcomes'/path.name) as measured:
                np.testing.assert_array_equal(measured['ids'],ids)
                ref,query = inputs(sample)
                field = library({key:net(ref,query)[0].numpy() for key,net in networks.items()},population)
                score = loss_table(np.stack(list(field.values())),measured['y'])[:len(field)]
                rows.append(dict(zip(field,score.tolist(),strict=True)))
                print(site,len(rows),flush=True)
        summary = summarize(rows,np.asarray(source['scores']),source['methods'])
        report['sites'][site] = dict(donors=source['donors'],**summary)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('history',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    raw = json.dumps(measure(args.folder,args.history),allow_nan=False,indent=2)+'\n'
    if args.output.exists() and args.output.read_text()!=raw:
        raise ValueError('Different stored outcomes')
    if not args.output.exists():
        args.output.write_text(raw)
