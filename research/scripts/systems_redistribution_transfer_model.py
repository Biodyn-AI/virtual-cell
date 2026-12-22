"""Study 822. No new laboratory exposure is used by fitting or prediction."""
import json
import sys

import numpy as np
import torch

from scripts import systems_redistribution_blind_model as history
from scripts.systems_redistribution_blind_inputs import SITES, preflight
from scripts.systems_serum_reader import BASE, receipt, require
from scripts.systems_serum_test import normal_pressure, sha, write
from vhcell import systems_redistribution_transfer_model as model


ROOT = BASE/'2026-12-18-systems-redistribution-transfer-model'


def historical_samples(chrom,q,trial=False):
    obs = []
    for tag,site in history.SOURCES:
        axis,x,y = history.source(tag,site,chrom,q)
        groups = history.split.split_axis(chrom[axis])
        if trial:
            ix = np.sort(np.concatenate([np.flatnonzero(groups==k)[:64] for k in range(4)]))
            axis,groups,x,y = axis[ix],groups[ix],x[ix],y[ix]
        obs.append((axis,groups,x,y))
    return obs


def query(states,axis,groups,pair,q,task):
    """No other index or sample-specific array is passed into a prediction."""
    controls = history.view(pair,groups,q)
    output = []
    for mode in model.MODES:
        pca,net = states[mode]
        packet = model.descriptor(controls,groups,pca[axis])
        pred = model.predict(net,packet,task)
        output.extend(pred if mode=='full' else pred[:1])
    forecasts = np.stack(output)
    require(forecasts.shape==(len(model.METHODS),len(axis)) and np.isfinite(forecasts).all(),
            'Invalid estimates')
    return forecasts


def train(folder,refs,observations):
    folder.mkdir(parents=True)
    records = {}
    for mode in model.MODES:
        normal_pressure()
        basis = model.basis(refs,mode)
        state = model.fit(observations,basis,mode)
        path = folder/(mode+'.pt')
        with path.open('xb') as f:
            torch.save((torch.from_numpy(basis),state),f)
        records[path.name] = sha(path)
        print('Saved',folder.name,mode,basis.shape,flush=True)
    return write(folder/'weights.json',records)


def restore(folder,pin):
    records = receipt(folder/'weights.json',pin)
    require(set(records)=={mode+'.pt' for mode in model.MODES},'Unexpected weights')
    states = {}
    for mode in model.MODES:
        path = folder/(mode+'.pt')
        require(sha(path)==records[path.name],'Changed basis or weights')
        pca,state = torch.load(path,weights_only=True,map_location='cpu')
        states[mode] = (pca.numpy(),state)
    return states


def issue_panel(home,states,chrom,task,site,q):
    root,files = history.inputs(task)
    first,estimates = None,[]
    for k in range(SITES[task][site]):
        member = f'{site}_{k}.npz'
        axis,g,pair = history.load_pair(root/member,files[member],chrom)
        if first is None:
            first = axis
        require(np.array_equal(axis,first),'Coordinates differ')
        estimates.append(query(states,axis,g,pair,q,task))
    arrays = dict(common=first,chromosome=chrom[first],groups=g,labels=model.METHODS,
                  predictions=np.stack(estimates,axis=2))
    home.mkdir(parents=True)
    path = home/'forecasts.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,**arrays)
    with np.load(path,allow_pickle=False) as f:
        require(set(f)==set(arrays) and all(np.array_equal(f[k],v) for k,v in arrays.items()),
                'Changed forecast packet')
    print('Issued',task,home.name,arrays['predictions'].shape,flush=True)
    return sha(path)


def execute(lock):
    code = preflight(ROOT,lock)
    preflight(history.controls.ROOT,history.INPUT_LOCK)
    normal_pressure()
    chrom,refs = history.reference()
    outputs = {task:{} for task in SITES}
    weights = {}
    for name,q in history.SETTINGS.items():
        folder = ROOT/'weights'/name
        weights[name] = train(folder,refs,historical_samples(chrom,q))
        states = restore(folder,weights[name])
        for task,sites in SITES.items():
            dest = ROOT/task/'predictions'
            for site in sites:
                normal_pressure()
                panel = dest/f'{site}_{name}'
                outputs[task][panel.name+'/forecasts.npz'] = issue_panel(panel,states,chrom,task,site,q)
        del states
    require(code==preflight(ROOT,lock),'Modified code')
    for task,files in outputs.items():
        note = dict(study=822,experiment=task,synthetic=False,methods=model.METHODS,
                    inputs=history.PINS[task],lock=lock,files=files,code=code,weights=weights)
        print(task,write(ROOT/task/'predictions'/'issued.json',note),flush=True)


def rehearse():
    normal_pressure()
    chrom,refs = history.reference()
    for q in history.SETTINGS.values():
        sources = historical_samples(chrom,q,trial=True)
        states = {}
        for mode in model.MODES:
            pca = model.basis(refs,mode)
            net = model.fit(sources,pca,mode,seeds=(822,),epochs=1,budget=128)
            states[mode] = (pca,net)
        axis = np.arange(0,len(chrom),10)
        pair = np.random.default_rng(822).integers(0,200,size=(len(axis),2))
        for task in SITES:
            forecasts = query(states,axis,history.split.split_axis(chrom[axis]),pair,q,task)
            print('Manufactured',task,q,forecasts.shape,flush=True)
    print(json.dumps(history.dependencies()))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1:] == ['rehearse']:
        rehearse()
    else:
        execute(sys.argv[1])
