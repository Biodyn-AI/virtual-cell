"""Create supplementary predictions from the sealed parent banks before any answer is released."""
import json
from pathlib import Path

import numpy as np

from scripts.repeat_adaptive_panel import EXPERTS, predict
from scripts.repeat_panel_holdout import digest
from scripts.repeat_sparse_issue import checked, read, verify_banks
from scripts.repeat_sparse_score import load_forecast
from scripts.repeat_surface_evaluate import verify_stage


def unopened(parent):
    if (parent/'authorized.json').exists() or (parent/'outcomes').exists():
        raise ValueError('Forecasts must be issued before parent release')


def read_fit(path,expected):
    if digest(path)!=expected:
        raise ValueError('Fit differs from registration')
    return json.loads(path.read_bytes())


def person(parent,key,bank,fit,dest):
    path = parent/'calibration'/(key+'.npz')
    sample = read(path)
    ids,cdf = load_forecast(parent,path,bank,protocol=214)
    selected = {k:cdf[bank['methods'].index(k)] for k in EXPERTS}
    predictions = predict(sample['x'],sample['y'],sample['query'],selected,fit)
    if not dest.exists():
        with dest.open('xb') as out:
            np.savez_compressed(out,ids=ids,source=digest(path),names=list(predictions),
                                cdf=np.stack(list(predictions.values())))
    check = checked(dest,digest(path),ids,list(predictions))
    if any(not np.array_equal(check[k],predictions[k]) for k in predictions):
        raise ValueError('Stored forecast differs from predictor')


def issue(parent,root):
    unopened(parent)
    verify_stage(root,'registered')
    verification = json.loads(Path('results/repeat_adaptive_registration.json').read_bytes())
    if verification['registered']!=json.loads((root/'registered.json').read_bytes()):
        raise ValueError('Registration receipt changed')
    for name,value in verification['outputs_sha256'].items():
        if digest(Path(name))!=value:
            raise ValueError('Code or dependency changed since registration')
    name = 'results/repeat_adaptive_fit.json'
    fit = read_fit(Path(name),verification['outputs_sha256'][name])
    banks = verify_banks(parent,protocol=214)
    output = root/'forecasts'
    output.mkdir(exist_ok=True)
    for site,expected in banks.items():
        path = parent/(site+'_bank.json')
        if digest(path)!=expected:
            raise ValueError('Parent forecast bank changed')
        bank = json.loads(path.read_bytes())
        for key in sorted(bank['entries']):
            person(parent,key,bank,fit,output/(key+'.npz'))
        print(site,len(bank['entries']),'reproduced',flush=True)
    unopened(parent)
    return banks
