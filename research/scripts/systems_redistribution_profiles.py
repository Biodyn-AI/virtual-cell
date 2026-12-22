"""Study 793. Historical serum and oxygen forecasts with nested expression references."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import systems_regional as regional
from scripts import systems_serum_test as serum
from scripts import systems_serum_split as split
from scripts import systems_oxygen_test as oxygen
from scripts.systems_serum_reader import BASE, REPO, receipt, require
from scripts.systems_serum_test import normal_pressure, sha, verify, write
from scripts.systems_promoters_issue import inventory
from vhcell import systems_redistribution_profiles as model
from vhcell.systems_decay_inference import standardize
from vhcell.systems_polysomes_context import consensus

PLAN = '323634d71b455f6a72a43e061581f5584b53a27b392699005dcbd06407d0e305'
NOMINEE = 'profile_consensus'
EXTRA = [NOMINEE,*model.INDIVIDUAL,'profile_average']
METHODS = oxygen.METHODS+EXTRA
PRIOR = {'serum':'7cd2cad02a54e2c48a276011cef9a6ce1f8d8ec40d7d8760b02cc5cc2f2bc429',
         'oxygen':'6a03b5ef5c9c06d2efe96666bb9139ff916e05964020724f5f7af9574e5da752'}
ROOTS = {'serum':BASE/'2026-12-18-systems-regional','oxygen':oxygen.ROOT}
PANELS = {'serum':serum.panels(False),'oxygen':oxygen.panels(False)}
INPUTS = {'cell-profiles':('3940b4e16f615c9ebff95b5a3551657016607c11bca92cc8d7b322ed5606ee8e','profiles.npz'),
          'tissue-initiation':('6e3bf35b3ef8463bd6c4a53c65f97738f714cec4a9b079cc59e84b2e35757ab9','starts.npz')}
CODE = ('scripts/systems_redistribution_profiles.py','src/vhcell/systems_redistribution_profiles.py',
        'tests/test_systems_redistribution_profiles.py','tests/test_systems_redistribution_profiles_issue.py',
        'scripts/systems_regional.py','src/vhcell/systems_regional.py','scripts/systems_serum_split.py',
        'src/vhcell/systems_polysomes_context.py','src/vhcell/systems_decay_inference.py',
        'src/vhcell/systems_response_basis.py','scripts/systems_serum_test.py',
        'scripts/systems_oxygen_test.py','scripts/systems_serum_reader.py',
        'scripts/systems_serum_roster.py','scripts/systems_promoters_issue.py',
        'scripts/systems_proteostasis_issue.py')


def stamp():
    return {k:sha(REPO/k) for k in CODE}


def average(previous,median):
    return .5*median+.25*(previous['regional_core']+previous['regional_mixed'])


def combine(raw,groups,outer,q,cache):
    """Match each gene to a forecast excluding both itself and the final outer group."""
    inner,truth = [],[]
    for k in range(4):
        if k==outer:
            continue
        held = tuple(sorted((k,outer)))
        packet = cache[held]
        ids = packet['indices']
        np.testing.assert_array_equal(ids,np.flatnonzero(np.isin(groups,held)))
        keep = groups[ids]==k
        validation = split.validation(raw,groups,outer,k,q)
        np.testing.assert_array_equal(validation['indices'],ids[keep])
        inner.append(packet['experts'][keep])
        truth.append(validation['y'])
    w = consensus(np.concatenate(inner),np.concatenate(truth))
    fitted = cache[outer,]
    np.testing.assert_array_equal(fitted['indices'],np.flatnonzero(groups==outer))
    return fitted['experts']@w,w


def references(axis):
    meta,_,_ = serum.features(axis)
    whole = np.asarray(serum.roster.reference().genes)
    attrs = regional.attributes(axis,whole)
    starts = profiles = None
    for folder,(pin,member) in INPUTS.items():
        root = BASE/('2026-12-18-systems-'+folder)/'issued'
        with np.load(inventory(root,pin,[member])[member]) as f:
            np.testing.assert_array_equal(f['genes'],whole)
            if folder=='cell-profiles':
                profiles = (f['cell'][axis],f['tissue'][axis])
            else:
                starts = np.column_stack((f['features'][axis],f['groups'][axis]))
    return meta['chromosome'],(attrs,meta['blocks']['source'],profiles,starts)


def fit_split(raw,groups,held,q,ref,original):
    packet = split.training(raw,groups,held,q)
    rows = np.flatnonzero(np.isin(groups,held))
    attrs,source,profiles,starts = ref
    fit = ~np.isin(groups,held)
    transcript = np.column_stack(regional.model.annotations(attrs,source,fit))
    normal,order = model.profiles(profiles,fit)
    learner = model.fit(packet,(transcript,normal,standardize(starts,fit),order))
    output = []
    for k in range(raw.shape[3]):
        query = split.query(raw[:,0,:,k],groups,held,q)
        np.testing.assert_array_equal(query['indices'],rows)
        output.append(learner(rows,query['x'],k))
    estimates = {name:np.stack([v[name] for v in output],axis=1) for name in model.INDIVIDUAL}
    with np.load(original) as f:
        np.testing.assert_array_equal(f['indices'],rows)
        older = f['full']
    shared = [estimates[k] for k in model.INDIVIDUAL[:3]+model.INDIVIDUAL[-3:]]
    experts = np.concatenate((np.stack(shared,axis=2),older),axis=2)
    if experts.shape!=(len(rows),raw.shape[3],9) or not np.isfinite(experts).all():
        raise ValueError('Missing cross-fit')
    return dict(indices=rows,experts=experts,**estimates)

def predict(folder,raw,axis,q,original):
    chrom,ref = references(axis)
    groups = split.split_axis(chrom)
    with np.load(original/'forecasts.npz') as f:
        for k,expected in dict(common=axis,chromosome=chrom,groups=groups,labels=oxygen.METHODS).items():
            np.testing.assert_array_equal(f[k],expected)
        previous = dict(zip(oxygen.METHODS,f['predictions'],strict=True))
    cache = {}
    shape = (len(axis),raw.shape[3])
    extra = {k:np.full(shape,np.nan) for k in EXTRA}
    for held in regional.HOLDS:
        normal_pressure()
        start = time.monotonic()
        filename = ''.join(map(str,held))+'.npz'
        packet = fit_split(raw,groups,held,q,ref,original/filename)
        with (folder/filename).open('xb') as f:
            np.savez_compressed(f,**packet)
        cache[held] = packet
        print(folder.name,filename,round(time.monotonic()-start,1),flush=True)
    coefficients = {}
    for k in range(4):
        packet = cache[k,]
        rows = packet['indices']
        extra[NOMINEE][rows],weights = combine(raw,groups,k,q,cache)
        coefficients[k] = weights.tolist()
        for name in model.INDIVIDUAL:
            extra[name][rows] = packet[name]
    extra['profile_average'] = average(previous,extra['profile_median'])
    serum.append(previous,extra,shape)
    require(list(previous)==METHODS,'Different forecast roster')
    write(folder/'coefficients.json',coefficients)
    with (folder/'forecasts.npz').open('xb') as f:
        np.savez_compressed(f,common=axis,chromosome=chrom,groups=groups,
                            labels=METHODS,predictions=np.stack(list(previous.values())))


def history(experiment,name):
    root = ROOTS[experiment]/'predictions'
    bank = receipt(root/'frozen.json',PRIOR[experiment])
    previous = root/name
    note = receipt(previous/'issued.json',bank['panels'][name])
    require(note['methods']==oxygen.METHODS and note['setting']==name and not note['synthetic']
            and not bank['synthetic'] and note['lock']==bank['lock']
            and note['acquisition']==bank['acquisition'],'Incorrect earlier release')
    names = ['forecasts.npz',*(''.join(map(str,h))+'.npz' for h in regional.HOLDS)]
    verify(previous,{k:note['files'][k] for k in names})
    if experiment=='serum':
        parent = receipt(serum.ROOT/'predictions/frozen.json',regional.PRIOR)
        require(parent['acquisition']==bank['acquisition'],'Wrong serum acquisition')
        return previous,serum.PRIVATE,parent
    return previous,oxygen.PRIVATE,bank


def execute(dest,experiment,name=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    code = stamp()
    require(sha(dest/'plan.md')==PLAN and sha(REPO/'docs/repeat_systems_redistribution_profiles_plan.md')==PLAN
            and json.loads((dest/'program.json').read_bytes())==code,'Unregistered code')
    root = dest/'predictions'
    signature = dict(study=793,plan=PLAN,code=code,nominee=NOMINEE,methods=METHODS,
                     prior=PRIOR,sources=INPUTS,runtime=serum.runtime())
    if experiment=='join':
        files = {}
        for tag,panels in PANELS.items():
            for panel in panels:
                home = root/tag/panel
                note = json.loads((home/'issued.json').read_bytes())
                want = dict(signature,experiment=tag,panel=panel)
                require({k:v for k,v in note.items() if k!='files'}==json.loads(json.dumps(want)),
                        'Unmatched forecast procedure')
                verify(home,note['files'])
                for key in ('issued.json','forecasts.npz'):
                    files[str((home/key).relative_to(root))] = sha(home/key)
        return write(root/'issued.json',dict(**signature,files=files))
    site,q = PANELS[experiment][name]
    previous,private,bank = history(experiment,name)
    axis,raw = serum.load_site(private,bank['acquisition'],site,bank['lock'],False)
    home = root/experiment/name
    home.mkdir(parents=True)
    predict(home,raw,axis,q,previous)
    require(code==stamp(),'Changed code during fit')
    return write(home/'issued.json',dict(**signature,experiment=experiment,panel=name,
                                         files=serum.inventory(home)))


if __name__=='__main__':
    print('Issued',execute(Path(sys.argv[1]).resolve(),*sys.argv[2:]),flush=True)
