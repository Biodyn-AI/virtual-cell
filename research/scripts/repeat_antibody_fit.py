"""Learn shared and tag-specific calibration from four earlier, already evaluated panels."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from scripts import repeat_antibody as layer
from scripts.repeat_antigen_evaluate import models
from scripts.repeat_panel_scores import load_forecast
from scripts.repeat_population import additional as previous, models as predictors
from scripts.repeat_surface_score import loss_table, GRID, WIDTHS, intervals


SOURCES = {210:('Xvir','NIH'),211:('Newcastle','MGB')}


def grams(base,terms,observed):
    """Retain the weighted squared error surface for each target, including cross terms."""
    if base.shape!=(*observed.shape,64) or observed.shape[1]!=7:
        raise ValueError('Invalid historical panel')
    residual = (observed[...,None]<=GRID[:-1])-base
    output = []
    for j in range(7):
        block = np.stack([t[:,j] for t in (*terms.values(),residual)])
        features = (block*np.sqrt(WIDTHS)).reshape(len(block),-1)
        output.append(features@features.T/len(base))
    return np.stack(output)


def estimate(gram,names,coefficients):
    """Unprojected calibration diagnostic. Deployment additionally enforces CDF validity."""
    vector = np.array([*[-np.asarray(coefficients[k]) for k in names],np.ones(7)]).T
    return np.einsum('mi,...mij,mj->...m',vector,gram,vector).mean(-1)


def training_report(names,groups):
    if set(groups)!={s for pair in SOURCES.values() for s in pair}:
        raise ValueError('Require all four studies')
    final = layer.fit(names,groups)
    omitted,diagnostics = {},{}
    for site,gram in groups.items():
        others = {s:v for s,v in groups.items() if s!=site}
        omitted[site] = layer.fit(names,others)
        n = len(gram)
        draws = np.random.default_rng(212).multinomial(n,np.full(n,1/n),16384)/n
        base = gram[..., -1,-1].mean(-1)
        diagnostics[site] = {'start':base.tolist()}
        for key,weights in [('exclude_site',omitted[site]),('full_fit',final)]:
            losses = estimate(gram,names,weights)
            gains = base-losses
            diagnostics[site][key] = dict(losses=losses.tolist(),percent=100*float(gains.mean()/base.mean()),
                                          improved=int(np.sum(gains>0)),
                                          **intervals(100*(draws@gains)/(draws@base),two_sites=True))
    return dict(names=names,deploy=final,omitted=omitted,diagnostics=diagnostics)


def extract(protocol,root,bank,models_folder,destination):
    """Use only model predictions whose training excluded the receiving acquisition."""
    score_file = 'repeat_panel_scores' if protocol==210 else 'repeat_reserve_scores'
    scores = Path('results',score_file+'.json.gz').read_bytes()
    source_digest = sha256(scores).hexdigest()
    audit = json.loads((root/'replay.json').read_bytes())
    if source_digest!=audit['score_sha256'] or audit['protocol']!=protocol:
        raise ValueError('Require previously validated scores before development')
    source = json.loads(gzip.decompress(scores))
    nets,hashes = models(models_folder)
    if protocol==210:
        spec = json.loads(Path('results/repeat_population_fit.json').read_bytes())
        five = predictors(bank,5,spec['hashes'])
    metadata = dict(protocol=protocol,source_sha256=source_digest,hashes=hashes)
    arrays = {}
    keep = ('consensus','depth_corrected','contrast','background','thinning','kumo')
    for site in SOURCES[protocol]:
        study = source['sites'][site]
        issued = json.loads((root/(site+'_bank.json')).read_bytes())
        if set(study['donors'])!=set(issued['entries']):
            raise ValueError('Changed historical roster')
        grams_by_person = []
        for j,token in enumerate(study['donors']):
            path = root/'calibration'/(token+'.npz')
            ids,forecasts = load_forecast(root,path,issued)
            with np.load(path) as raw,np.load(root/'outcomes'/path.name) as measured:
                sample = {k:raw[k] for k in ('x','y','query')}
                np.testing.assert_array_equal(ids,measured['ids'])
                y = measured['y']
            np.testing.assert_allclose(loss_table(forecasts[-1:],y)[0],study['scores'][j][-1],
                                       rtol=0.,atol=1.e-11)
            keys = keep if protocol==210 else keep+('context','large_mean')
            field = {k:forecasts[issued['methods'].index(k)].copy() for k in keys}
            del forecasts
            if protocol==210:
                extra,_ = previous(five,sample)
                field.update(extra)
            more,ref,errors = layer.additional(nets,sample)
            field.update(more)
            base,terms = layer.columns(field,sample['x'],sample['query'],ref,errors)
            if metadata.setdefault('names',list(terms))!=list(terms):
                raise ValueError('Variable calibration columns')
            grams_by_person.append(grams(base,terms,y))
            print(site,j+1,flush=True)
        arrays[site] = np.stack(grams_by_person)
    if destination.exists():
        raise FileExistsError(destination)
    np.savez_compressed(destination,metadata=json.dumps(metadata),**arrays)


def calibrate(folder,output):
    groups,records = {},{}
    for protocol,sites in SOURCES.items():
        path = folder/f'gram{protocol}.npz'
        with np.load(path) as values:
            meta = records[protocol] = json.loads(str(values['metadata']))
            meta['moments_sha256'] = sha256(path.read_bytes()).hexdigest()
            if meta['protocol']!=protocol or meta['names']!=records[210]['names']:
                raise ValueError('Unexpected stored metadata')
            groups.update({site:values[site] for site in sites})
    report = training_report(records[210]['names'],groups)
    report.update(sources=records,hashes=records[211]['hashes'])
    text = json.dumps(report,indent=2,allow_nan=False)+'\n'
    if output.exists() and output.read_text()!=text:
        raise ValueError('Different frozen coefficients')
    if not output.exists():
        output.write_text(text)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='action',required=True)
    collect = commands.add_parser('collect')
    collect.add_argument('protocol',type=int,choices=SOURCES)
    for name in ('history','bank','models','destination'):
        collect.add_argument(name,type=Path)
    train = commands.add_parser('fit')
    train.add_argument('folder',type=Path)
    train.add_argument('spec',type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.action=='collect':
        extract(args.protocol,args.history,args.bank,args.models,args.destination)
    else:
        calibrate(args.folder,args.spec)
