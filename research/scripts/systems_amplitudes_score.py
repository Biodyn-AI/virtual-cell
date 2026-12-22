"""Evaluate RNA amplitude transfer against all earlier methods and scaled variants."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import systems_fusion_score as previous
from scripts.systems_fusion_score import (CASCADE, CONTROLS, EXTERNAL, REPO, SERIES,
    build_field, digest, duplicates, groups, losses, metrics, roster, summarize, write_report)

PLAN = 'c58c3bd944606508622e6a882769527f3621814204f3892261929b5a4914714b'
PINS = {**previous.PINS,'645':{
    "Kiselev": "3708a27c109c3ac6d79d2cf82ba84993b36d34f416031d77afc65ff07452ba83",
    "Weizmann": "ae9ea90b3f5de768817d8114e337540894399fcd0c07616995dc9f7a67bbbada",
    "Manchester": "e611d2e522505b807a0ef95a515d56ba25e90bad227e355166a5c874beda06e1"
}}
MODELS = ['amp_'+key for key in ('recurrent','mean','scaled_half','scaled_three_quarters',
    'shared','fixed','rigid','uniform','no_private','immediate','unnormalized','common',
    'step','broad','anchor','gaussian')]
NOMINEE = MODELS[0]
NOMINEES = [NOMINEE]


def check_release(record,ref):
    for k in ('receiver','sources','held','upstream','references','count_source',
              'manchester','manchester_array','design','input','auxiliary'):
        if record[k]!=ref[k]:
            raise ValueError('Different source permissions')
    if (record['models']!=MODELS or record['nominee']!=NOMINEE
            or sorted(record['outputs'])!=sorted(ref['held'])):
        raise ValueError('Unregistered study')


def scopes(group,labels):
    if group.startswith('Manchester_'):
        return {'expanded':labels}
    shared = [k for k in labels if not k.startswith(('fusion_','size_'))]
    if shared[-16:]!=MODELS or sum(k.startswith('fusion_') for k in labels)!=16:
        raise ValueError('Misordered study groups')
    return {'family':MODELS,'matched':shared[-87:],'expanded':labels}


def augment(labels,x,names,y):
    if (list(names)!=MODELS or y.shape!=(len(MODELS),*x.shape[1:]) or len(x)!=len(labels)
            or not np.isfinite(y).all()):
        raise ValueError('Unrecognized amplitude models')
    full = labels+MODELS
    p = np.concatenate([x,y])
    extra = {}
    for key in ['pulse_response','pulse_recovery','cov_transfer',NOMINEE]:
        for pct in ([25] if key==NOMINEE else [])+[125,150,200]:
            extra[f'size_{pct}_{key}'] = (pct/100.)*p[full.index(key)]
    return full+list(extra),np.concatenate([p,np.stack(list(extra.values()))])


def assemble(folders,scope,pins):
    refs = previous.authenticate(folders)
    forecasts = {}
    for lab,pin in PINS['645'].items():
        folder = folders['645']/lab
        src = folder/'issued.json'
        if digest(src)!=pin:
            raise ValueError('Changed 645 receipt')
        meta = json.loads(src.read_bytes())
        check_release(meta,refs['633',lab])
        if any(digest(REPO/k)!=v for k,v in meta['code'].items()):
            raise ValueError('Changed model')
        for k,stamp in meta['outputs'].items():
            path = folder/(k+'.npz')
            if digest(path)!=stamp:
                raise ValueError('Changed forecast')
            with np.load(path) as a,np.load(folders['633']/lab/path.name) as b:
                for key in ('genes','minutes'):
                    np.testing.assert_array_equal(a[key],b[key])
                if SERIES[k]!=lab or list(a['names'])!=MODELS:
                    raise ValueError('Unknown assay')
                forecasts[k] = a['predictions']
    trials,labels,design = previous.assemble(folders,scope,pins)
    for key,(y,x,g) in trials.items():
        name = key if scope=='original' else EXTERNAL
        current,p = augment(labels,x,MODELS,forecasts[name])
        trials[key] = y,p,g
    return trials,current,design


def assess(out,scope,pins,trials,labels,design):
    overview = dict(scope=scope,pins=PINS,earlier=pins,controls=CONTROLS,cascade=CASCADE,
                    models=labels,summary={},files={},metrics={},duplicates={})
    out.mkdir()
    for key,trial in trials.items():
        overview['metrics'][key] = metrics(trial,labels,design[key]['minutes'])
        overview['duplicates'][key] = duplicates(labels,trial[1])
    for group,keys in groups(scope).items():
        chrom = roster(trials,keys)
        for subset,methods in scopes(group,labels).items():
            tag = group+'_'+subset
            titles,spec = build_field(methods)
            ids = [labels.index(k) for k in methods]
            print(tag,len(titles),flush=True)
            entries = []
            for key in keys:
                y,p,c = trials[key]
                entries.append(losses(y,p[ids],c,chrom,spec))
            rows = summarize(entries,titles,spec,NOMINEES,611)
            report = dict(comparisons=rows,models=methods,chromosomes=chrom,seed=611,
                losses=[dict(series=k,counts=n.tolist(),sums=v.tolist())
                        for k,(v,n) in zip(keys,entries,strict=True)])
            folder = out/tag
            folder.mkdir()
            write_report(folder,report)
            overview['files'][tag] = digest(folder/'comparisons.json.gz')
            overview['summary'][tag] = [r for r in rows if r['comparison'] in methods
                                         or r['comparison'] in ('field','own_pairs')]
            del report,rows,entries
    write_report(out,overview)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    run = json.loads(args.spec.read_bytes())
    folders = {k:Path(v) for k,v in run['folders'].items()}
    if digest(REPO/'docs/repeat_systems_amplitudes_test_plan.md')!=PLAN:
        raise ValueError('Plan changed')
    scope,pins = run['scope'],run['additional']
    assess(args.output,scope,pins,*assemble(folders,scope,pins))
