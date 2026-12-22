"""Study 818. Train and replay on historical assays, then issue control-only forecasts."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from scripts import systems_redistribution_blind_inputs as controls
from scripts import systems_redistribution_nested as nested
from scripts import systems_redistribution_profiles as profiles
from scripts import systems_serum_split as split
from scripts.systems_serum_reader import BASE, REPO, receipt, require
from scripts.systems_serum_test import normal_pressure, sha, write
from vhcell import systems_redistribution_blind_model as model
from vhcell.systems_decay_inference import standardize


ROOT = BASE/'2026-12-18-systems-redistribution-blind-model'
SOURCES = [(tag,site) for tag,site,q in nested.PANELS.values() if q==.1]
SETTINGS = {'primary':.1,'sensitivity':1.}
PINS = {'drug':'71390a6c96bb093c47b3ad452f97002a7db57f815b03c0a4099f14846d510479',
        'state':'8a3f8e20279543cccabeeba3a5e30eafff8fec8d8d02e0848de455a987224255'}
INPUT_LOCK = '023a579f4d9038bc6187785347528b15baef543f4149d6c32916713c23c60fca'


def view(pair,groups,q):
    features = np.empty((len(pair),6))
    for k in range(4):
        packet = split.query(pair,groups,(k,),q)
        features[packet['indices']] = packet['x']
    return features


def history(raw,groups,q):
    """Match the scoring transformation, leaving out the queried index in every target."""
    n,r = raw.shape[0],raw.shape[-1]
    require(raw.shape==(n,2,2,r) and r in (2,3,4) and set(groups)==set(range(4))
            and np.isfinite(raw).all() and (raw>=0.).all(),'Invalid history')
    x = np.empty((n,r,6))
    y = np.empty((n,r,5))
    for k in range(4):
        hold = groups==k
        med = split._scale(raw[~hold])
        x[hold] = split._features(raw[hold,0],med[0],q)
        labels,_ = split._target(raw[hold],med,q)
        y[hold] = profiles.model.labels(dict(x=x[hold],labels=labels))
    return x,y


def reference():
    whole = np.arange(19301)
    chrom,(attrs,source,panels,starts) = profiles.references(whole)
    fit = np.ones(len(whole),bool)
    transcript = np.column_stack((*profiles.regional.model.annotations(attrs,source,fit),
                                  standardize(starts,fit)))
    atlas = profiles.model.profiles(panels,fit)[0]
    require(np.isfinite(transcript).all() and np.isfinite(atlas).all(),'Invalid atlas')
    print('Features',transcript.shape,atlas.shape,flush=True)
    return np.asarray(chrom),(transcript,atlas)


def source(tag,site,chrom,q):
    base,pin = nested.INPUTS[tag]
    note = receipt(base/'issued.json',pin)
    path = base/(site+'.npz')
    axis,raw = nested.read(path,note['files'][path.name])
    return axis,*history(raw,split.split_axis(chrom[axis]),q)


def fit_sources(folder,chrom,refs,q):
    folder.mkdir(parents=True)
    weights = []
    for tag,site in SOURCES:
        normal_pressure()
        axis,x,y = source(tag,site,chrom,q)
        path = folder/f'{tag}_{site}.pt'
        learned = model.fit(axis,x,y,refs)
        with path.open('xb') as f:
            torch.save(learned,f)
        # Reopen the persisted fit to ensure the actual prediction uses the released bytes.
        state = torch.load(path,weights_only=True,map_location='cpu')
        weights.append(state)
        print('Saved',path.name,len(axis),sha(path),flush=True)
    return weights


def predict(states,axis,pair,groups,refs,task,q,nseed=len(model.SEEDS)):
    x = view(pair,groups,q)
    draws = [model.evaluate(state,axis,x,refs) for state in states]
    variants = {key:np.concatenate([v[key] for v,_ in draws]) for key in model.MODES}
    sim = np.stack([s for _,s in draws])
    forecast = model.combine(variants,sim,task,nseed)
    require(forecast.shape==(len(model.METHODS),len(axis)) and np.isfinite(forecast).all(),
            'Invalid forecast')
    return forecast


def inputs(task):
    home = controls.ROOT/task/'issued'
    note = receipt(home/'issued.json',PINS[task])
    sites = controls.SITES[task]
    names = {f'{site}_{k}.npz' for site,r in sites.items() for k in range(r)}
    require(note['study']==816 and note['experiment']==task and note['sites']==sites
            and note['lock']==INPUT_LOCK and note['acquisition']==controls.SOURCE[task][1]
            and note['synthetic'] is False and set(note['files'])==names,'Wrong release')
    return home,note['files']


def load_pair(path,digest,chrom):
    require(sha(path)==digest,'Changed control file')
    with np.load(path,allow_pickle=False) as archive:
        require(set(archive)=={'common','chromosome','groups','pair'},'Unexpected input field')
        axis,labels,groups,pair = (archive[k] for k in ('common','chromosome','groups','pair'))
    require(axis.ndim==1 and axis.dtype.kind in 'iu' and 10000<=len(axis)<=len(chrom)
            and 0<=axis[0]<=axis[-1]<len(chrom) and np.all(axis[1:]>axis[:-1])
            and len(set(labels))>=20 and np.array_equal(chrom[axis],labels)
            and np.array_equal(groups,split.split_axis(labels)) and pair.shape==(len(axis),2)
            and np.isfinite(pair).all() and (pair>=0).all() and (pair<2**53).all()
            and (pair==np.floor(pair)).all(),'Invalid controls')
    return axis,groups,pair


def panel(folder,states,chrom,refs,task,site,q):
    home,members = inputs(task)
    first,forecasts = None,[]
    for k in range(controls.SITES[task][site]):
        name = f'{site}_{k}.npz'
        axis,groups,pair = load_pair(home/name,members[name],chrom)
        if first is None:
            first = axis
        require(np.array_equal(axis,first),'Changed genes')
        forecasts.append(predict(states,axis,pair,groups,refs,task,q))
    payload = dict(common=first,chromosome=chrom[first],groups=groups,
                   labels=model.METHODS,predictions=np.stack(forecasts,axis=2))
    folder.mkdir(parents=True)
    path = folder/'forecasts.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,**payload)
    with np.load(path,allow_pickle=False) as saved:
        require(set(saved)==set(payload) and all(np.array_equal(saved[k],v)
                for k,v in payload.items()),'Forecast round trip failed')
    print('Issued',task,folder.name,flush=True)
    return sha(path)


def execute(lock):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    code = controls.preflight(ROOT,lock)
    controls.preflight(controls.ROOT,INPUT_LOCK)
    normal_pressure()
    chrom,refs = reference()
    ledgers = {task:{} for task in PINS}
    for setting,q in SETTINGS.items():
        states = fit_sources(ROOT/'weights'/setting,chrom,refs,q)
        for task,sites in controls.SITES.items():
            dest = ROOT/task/'predictions'
            for site in sites:
                normal_pressure()
                folder = dest/f'{site}_{setting}'
                ledgers[task][folder.name+'/forecasts.npz'] = panel(
                    folder,states,chrom,refs,task,site,q)
        del states
    require(code==controls.preflight(ROOT,lock),'Changed code')
    for task,files in ledgers.items():
        note = dict(study=818,experiment=task,synthetic=False,methods=model.METHODS,
                    inputs=PINS[task],lock=lock,files=files,code=code)
        print(task,write(ROOT/task/'predictions'/'issued.json',note),flush=True)


def dependencies():
    return sorted({str(Path(m.__file__).resolve().relative_to(REPO)) for m in list(sys.modules.values())
                   if getattr(m,'__file__',None) and Path(m.__file__).resolve().is_relative_to(REPO)
                   and Path(m.__file__).suffix=='.py' and Path(m.__file__).is_file()})


def rehearse():
    """Use only the six historical experiments to check the complete forecast path."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    normal_pressure()
    chrom,refs = reference()
    for q in SETTINGS.values():
        states = []
        for tag,site in SOURCES:
            axis,x,y = source(tag,site,chrom,q)
            states.append(model.fit(axis[:800],x[:800],y[:800],refs,seeds=(818,),epochs=1))
            print('Source',tag,site,q,x.shape,flush=True)
        axis = np.arange(0,len(chrom),10)
        pair = np.random.default_rng(818).integers(0,200,size=(len(axis),2))
        for task in PINS:
            estimates = predict(states,axis,pair,split.split_axis(chrom[axis]),refs,task,q,nseed=1)
            print('Synthetic',task,q,estimates.shape,flush=True)
    print(json.dumps(dependencies()))


if __name__=='__main__':
    if sys.argv[1:] == ['rehearse']:
        rehearse()
    else:
        execute(sys.argv[1])
