"""Study 805. Fit and check the two levels of chromosome-held RNA calibration."""
from functools import lru_cache
from itertools import combinations
import json
import sys
import numpy as np

from scripts import systems_redistribution_nested as nested
from scripts import systems_redistribution_profiles as profile
from scripts.systems_serum_reader import BASE, REPO, receipt, require
from scripts.systems_serum_test import normal_pressure, sha, write
from scripts.systems_serum_split import _scale, _features, _target
from vhcell import systems_redistribution_gate as model


ROOT = BASE/'2026-12-18-systems-redistribution-gate'
PLAN = 'docs/repeat_systems_redistribution_gate_plan.md'
PIN = 'eec6ec81431d9692d40fdbd0e00b3fee4fbfb310c84c47301d228851391130be'
BASES = ('profile_median','regional_core','regional_mixed','regional')
HOLDS = tuple(t for k in (1,2,3) for t in combinations(range(4),k))
SOURCES = {'drug':('forecast','550d2245a9b8d54094ce241a7097d86391ff2d16f55f43be78031e61ac3b5917'),
           'earlier':('profiles','3d5868281bc1a4a2d37cfc596c0868cddf70726aa685b87c320fbcfa78cd42d4')}


def views(raw,g,held,q):
    """Use training medians for this exclusion. No held outcomes are copied."""
    selected = np.isin(g,held)
    scale = _scale(raw[~selected])
    return _features(raw[selected,0],scale[0],q)


def prepare(raw,g,held,q,lookup):
    """Assemble one out-of-fold estimate for each training gene in gene order."""
    train = np.flatnonzero(~np.isin(g,held))
    y = np.full((len(train),raw.shape[3]),np.nan)
    x = np.empty((*y.shape,6))
    values = None
    for inner in sorted(set(range(4))-set(held)):
        folds = tuple(sorted((*held,inner)))
        rows = g[train]==inner
        ids = np.flatnonzero(np.isin(g,folds))
        keep = g[ids]==inner
        np.testing.assert_equal(ids[keep],train[rows])
        # These labels are confined to the inner validation group.
        scale = _scale(raw[~np.isin(g,folds)])
        y[rows] = _target(raw[train[rows]],scale,q)[0]['y']
        x[rows] = _features(raw[train[rows],0],scale[0],q)
        part = lookup(folds)[keep]
        if values is None:
            values = np.full((*y.shape,part.shape[2]),np.nan)
        values[rows] = part
    require(all(np.isfinite(u).all() for u in (y,x,values)),'Incomplete inner calibration')
    return train,y,x,values


def regional(raw,g,support,cache,held,q):
    """Reconstruct the original calibration, including its feature and row order."""
    def packet(folds):
        ids,block = cache[folds]
        np.testing.assert_equal(ids,np.flatnonzero(np.isin(g,folds)))
        return block
    train,y,x,values = prepare(raw,g,held,q,packet)
    test = np.flatnonzero(np.isin(g,held))
    obs = views(raw,g,held,q)
    z = packet(held)
    location = model.smooth_location(x)
    def fitted(col):
        def features(data,inputs,idx):
            columns = np.concatenate((data[:,:,:15],data[:,:,col:col+3]),axis=2)
            return model.stack_matrix(columns,inputs,support[idx],location)
        beta = model.calibrate(features(values,x,train),y)
        return features(z,obs,test)@beta
    return np.stack((z[:,:,21],fitted(15),z[:,:,18],fitted(18)),axis=2)


def forecast(raw,g,support,cache,q,k,layers=None):
    if layers is None:
        def layers(held):
            return regional(raw,g,support,cache,held,q)
    train,y,x,z = prepare(raw,g,(k,),q,layers)
    return model.adjust(z,x,support[train],y,layers((k,)),views(raw,g,(k,),q),support[g==k],q)


def predict(raw,g,support,cache,q,original):
    @lru_cache(maxsize=10)
    def layers(held):
        return regional(raw,g,support,cache,held,q)
    estimates = np.full((len(model.METHODS),len(g),raw.shape[3]),np.nan)
    info = {}
    for k in range(4):
        normal_pressure()
        check = layers((k,))
        np.testing.assert_allclose(check,original[g==k],rtol=1.e-6,atol=2.e-7)
        pred,coef = forecast(raw,g,support,cache,q,k,layers)
        require(list(pred)==model.METHODS,'Prediction order changed')
        estimates[:,g==k] = np.stack(list(pred.values()))
        info[k] = dict(coefficients=coef,max_error=float(np.max(abs(check-original[g==k]))))
    require(np.isfinite(estimates).all(),'Missing estimates')
    return estimates,info

def assemble(groups,triple,previous):
    """Use the exact feature sequence of the 765 model fit on each training split."""
    cache = {}
    for folds in HOLDS:
        rows = np.flatnonzero(np.isin(groups,folds))
        if len(folds)==3:
            k, = set(range(4))-set(folds)
            z = triple(k)
            np.testing.assert_equal(z['train'],np.flatnonzero(groups==k))
            np.testing.assert_equal(z['indices'],rows)
            values = z['values']
        else:
            older,post,reg,net = previous(folds)
            for part in (older,post,reg,net):
                np.testing.assert_equal(part['indices'],rows)
            shared = [older[name] for name in nested.regional.HISTORY]
            shared.extend(post[name] for name in nested.regional.EXPERTS)
            values = np.concatenate((np.stack(shared,axis=2),reg['core'],reg['full'],
                                     net['profile_median'][:,:,None]),axis=2)
        require(values.shape[2]==(21 if len(folds)==3 else 22) and np.isfinite(values).all(),
                'Invalid reconstruction bank')
        cache[folds] = rows,values
    return cache


def archive(home,files):
    def load(name):
        require(sha(home/name)==files[name],'Changed fit cache')
        with np.load(home/name) as f:
            return dict(f)
    return load


def frozen(tag,name):
    """Authenticate each layer of the three different historical storage layouts."""
    drug = tag=='drug'
    slug,pin = SOURCES['drug' if drug else 'earlier']
    base = BASE/('2026-12-18-systems-redistribution-'+slug)/'predictions'
    joined = receipt(base/'issued.json',pin)
    key = name if drug else tag+'/'+name
    home = base/key
    panel_pin = joined['panels'][key] if drug else joined['files'][key+'/issued.json']
    note = receipt(home/'issued.json',panel_pin)
    require(note['files']['forecasts.npz']==joined['files'][key+'/forecasts.npz'],'Split drift')
    newer = archive(home,note['files'])
    if drug:
        def middle(path):
            return newer('prior/'+path)
    else:
        def source(root,pin):
            parent = receipt(root/'predictions/frozen.json',pin)
            folder = root/'predictions'/name
            panel = receipt(folder/'issued.json',parent['panels'][name])
            require(panel['acquisition']==nested.INPUTS[tag][1],'Assay mismatch')
            return archive(folder,panel['files'])
        middle = source(profile.ROOTS[tag],profile.PRIOR[tag])
    if tag=='serum':
        early = source(nested.serum.ROOT,nested.regional.PRIOR)
    else:
        def early(path):
            return middle('earlier/'+path)
    def previous(folds):
        file = ''.join(map(str,folds))+'.npz'
        return early('no_estradiol/'+file),early('posterior/'+file),middle(file),newer(file)
    return previous,newer('forecasts.npz')


def panels(key,joined):
    tag,site,q = nested.PANELS[key]
    base,pin = nested.INPUTS[tag]
    path = base/(site+'.npz')
    assay = receipt(base/'issued.json',pin)['files'][path.name]
    axis,raw = nested.read(path,assay)
    root = nested.ROOT/'fits'/key
    note = receipt(root/'issued.json',joined['panels'][key])
    require(note['study']==804 and not note['trial'] and note['input']==assay
            and note['q']==q and note['labels']==nested.LABELS
            and note['script']==sha(REPO/nested.SCRIPT),'Different innermost fit')
    triple = archive(root,note['files'])
    meta = triple('axis.npz')
    previous,original = frozen(tag,key.split('_',1)[1])
    for field in ('groups','common','chromosome'):
        np.testing.assert_equal(meta[field],original[field])
    np.testing.assert_equal(axis,meta['common'])
    np.testing.assert_equal(meta['groups'],nested.split.split_axis(meta['chromosome']))
    np.testing.assert_equal(original['labels'],profile.METHODS)
    initial = np.stack([original['predictions'][profile.METHODS.index(k)] for k in BASES],axis=-1)
    np.testing.assert_allclose(model.anchor(initial),original['predictions'][-1],rtol=0.,atol=2.e-15)
    cache = assemble(meta['groups'],lambda k:triple(f'{k}.npz'),previous)
    return raw,meta,initial,cache

def run(key,nested_pin,code):
    require(key in nested.PANELS or key=='join','Unknown study')
    require(sha(REPO/PLAN)==PIN and sha(ROOT/'program.json')==code,'Changed forecast')
    nested.serum.verify(REPO,json.loads((ROOT/'program.json').read_bytes()))
    joined = receipt(nested.ROOT/'fits/issued.json',nested_pin)
    require(joined['study']==804 and set(joined['panels'])==set(nested.PANELS)
            and joined['lock']==nested.LOCK and joined['plan']==nested.PLAN_PIN,'Wrong input')
    common = dict(study=805,methods=model.METHODS,prior=nested_pin,plan=PIN,program=code,
                  sources={name:pin for name,(_,pin) in SOURCES.items()})
    root = ROOT/'predictions'
    if key=='join':
        files,issued = {},{}
        for name in nested.PANELS:
            folder = root/name
            path = folder/'issued.json'
            issued[name] = sha(path)
            item = receipt(path,issued[name])
            require(item==dict(common,key=name,files=item['files']),'Different program')
            nested.serum.verify(folder,item['files'])
            files[name+'/issued.json'] = issued[name]
            files.update({name+'/'+k:v for k,v in item['files'].items()})
        return write(root/'issued.json',dict(common,panels=issued,files=files))
    raw,meta,initial,cache = panels(key,joined)
    predictions,info = predict(raw,meta['groups'],meta.pop('support'),cache,nested.PANELS[key][2],initial)
    folder = root/key
    folder.mkdir(parents=True)
    with (folder/'forecasts.npz').open('xb') as f:
        np.savez_compressed(f,**meta,labels=model.METHODS,predictions=predictions)
    write(folder/'coefficients.json',info)
    print(key,'reconstruction',max(item['max_error'] for item in info.values()),flush=True)
    return write(folder/'issued.json',dict(common,key=key,files=nested.serum.inventory(folder)))


if __name__=='__main__':
    print('Issued',run(*sys.argv[1:]),flush=True)
