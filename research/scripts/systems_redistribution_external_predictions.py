"""Study 812. Freeze RNA forecasts for both sites before assessing either one."""
from pathlib import Path
import json
import sys
import numpy as np
import torch

from scripts import systems_redistribution_forecast as prior
from scripts import systems_redistribution_gate as gate
from scripts import systems_redistribution_nested as nested
from scripts import systems_redistribution_profiles as profile
from scripts import systems_redistribution_components as fixed
from scripts.systems_serum_reader import BASE, REPO, receipt, require
from scripts.systems_serum_test import inventory, normal_pressure, sha, verify, write

ROOT = BASE/'2026-12-18-systems-redistribution-external-predictions'
PLAN = 'docs/repeat_systems_redistribution_external_predictions_plan.md'
PIN = '6e22eb66ebc0d8e9accab9d32d195ebac850166c3b0dce9341836f0b50211449'
WORKER = 'scripts/systems_redistribution_external_legacy.py'
SITES = {'drug':{'NYU':2,'MontrealC':3,'MontrealD':3},'state':{'Brown':3,'Leuven':3}}
TRIPLES = ['equal_thirds','swap_regional','swap_convex']
METHODS = profile.METHODS+TRIPLES+gate.model.METHODS
PRIMARY,SECONDARY = 'four_adjustment','profile_average'


def panels(experiment):
    require(experiment in SITES,'Unregistered pair')
    return {f'{site}_{setting}':(site,r,q) for setting,q in [('primary',.1),('sensitivity',1.)]
            for site,r in SITES[experiment].items()}


def validate(experiment,item,fit,score,acquisition):
    require(item['study']=={'drug':811,'state':814}[experiment] and item['synthetic'] is False
            and item['lock']==acquisition and item['locks']=={'812':fit,'813':score}
            and set(item['files'])=={site+'.npz' for site in SITES[experiment]},'Acquisition mismatch')


def check(axis,chrom,raw,r):
    require(axis.ndim==1 and axis.dtype.kind in 'iu' and len(axis)>=10000 and axis[0]>=0
            and axis[-1]<19301 and np.all(axis[1:]>axis[:-1]) and chrom.shape==axis.shape
            and len(np.unique(chrom))>=20 and raw.shape==(len(axis),2,2,r)
            and raw.dtype.kind in 'ifu' and np.isfinite(raw).all() and (raw>=0).all()
            and np.all(raw==np.floor(raw)),'Invalid assay')


def expand(previous,additional):
    bank = dict(zip(profile.METHODS,previous,strict=True))
    triples = fixed.mixtures(bank)
    joined = np.concatenate((previous,np.stack([triples[name] for name in TRIPLES]),additional))
    require(joined.shape==(196,*previous.shape[1:]) and np.isfinite(joined).all(),'Incomplete bank')
    return joined


def preflight(root,lock):
    require((root/'frozen.sha256').is_file() and sha(root/'frozen.sha256')==lock,'Unknown forecast lock')
    for line in (root/'frozen.sha256').read_text().splitlines():
        pin,name = line.split('  ',1)
        require(sha(root/name)==pin,'Changed lock member')
    require(sha(root/'plan.md')==PIN and sha(REPO/PLAN)==PIN,'Changed plan')
    verify(REPO,json.loads((root/'program.json').read_bytes()))
    prior.check_overlay(root)
    require(Path(profile.split.__file__).resolve()==root/'overlay'/prior.SPLIT,'Missing isolated reader')


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def fit(home,path,pin,q):
    """Use only the original reference features and permitted local calibration labels."""
    normal_pressure()
    axis,raw = nested.read(path,pin)
    home.mkdir(parents=True)
    for worker,folder,args in ((WORKER,'prior',(q,home/'prior')),
                               (nested.SCRIPT,'nested',(home/'nested',q,0))):
        source = REPO/worker
        nested.source.launch(nested.SNAPSHOT,nested.LOCK,source,sha(source),
                             path,pin,*args)
        note = json.loads((home/folder/'issued.json').read_bytes())
        verify(home/folder,note['files'])
    require(note['input']==pin and note['q']==q and not note['trial']
            and note['labels']==nested.LABELS,'Incorrect nested layer')
    extra = gate.archive(home/'nested',note['files'])
    nested_axis = extra('axis.npz')
    profiles = home/'profiles'
    profiles.mkdir()
    profile.predict(profiles,raw,axis,q,home/'prior')
    verify_profile(profiles,home/'prior',axis,raw.shape[-1])
    with np.load(profiles/'forecasts.npz') as f:
        for field in ('common','chromosome','groups'):
            np.testing.assert_equal(f[field],nested_axis[field])
        previous = f['predictions']
    groups = nested_axis['groups']
    def previous_models(held):
        file = ''.join(map(str,held))+'.npz'
        early = home/'prior/earlier'
        parts = []
        for folder in (early/'no_estradiol',early/'posterior',home/'prior',profiles):
            with np.load(folder/file) as z:
                parts.append(dict(z))
        return parts
    cache = gate.assemble(groups,lambda k:extra(f'{k}.npz'),previous_models)
    original = np.stack([previous[profile.METHODS.index(k)] for k in gate.BASES],axis=-1)
    added,coef = gate.predict(raw,groups,nested_axis.pop('support'),cache,q,original)
    write(home/'coefficients.json',coef)
    with (home/'forecasts.npz').open('xb') as f:
        np.savez_compressed(f,**nested_axis,labels=METHODS,predictions=expand(previous,added))


def verify_profile(profiles,previous,axis,r):
    with np.load(profiles/'forecasts.npz') as f,np.load(previous/'forecasts.npz') as before:
        np.testing.assert_equal(f['common'],axis)
        np.testing.assert_equal(f['groups'],nested.split.split_axis(f['chromosome']))
        for key in ('common','chromosome','groups'):
            np.testing.assert_equal(f[key],before[key])
        np.testing.assert_equal(f['labels'],profile.METHODS)
        np.testing.assert_equal(before['labels'],profile.METHODS[:173])
        require(f['predictions'].shape==(185,len(axis),r),'Incorrect replicate count')
        np.testing.assert_equal(f['predictions'][:173],before['predictions'])


def join(dest,signature):
    files,panels_pins = {},{}
    axis = None
    for name,(_,r,_) in panels(signature['experiment']).items():
        folder = dest/name
        pin = sha(folder/'issued.json')
        info = receipt(folder/'issued.json',pin)
        require(info==dict(signature,panel=name,files=info['files']),'Protocol changed during trial')
        verify(folder,info['files'])
        with np.load(folder/'forecasts.npz') as f:
            if axis is None:
                axis = f['common']
            np.testing.assert_equal(f['common'],axis)
            np.testing.assert_equal(f['labels'],METHODS)
            predictions = f['predictions']
            require(predictions.shape==(196,len(axis),r) and np.isfinite(predictions).all(),
                    'Incomplete site')
            np.testing.assert_equal(expand(predictions[:185],predictions[188:]),predictions)
        files[name+'/forecasts.npz'] = info['files']['forecasts.npz']
        panels_pins[name] = pin
    return write(dest/'issued.json',dict(signature,files=files,panels=panels_pins))


def execute(experiment,key,pin,lock):
    registered = panels(experiment)
    preflight(ROOT,lock)
    configure()
    source = ROOT.with_name('2026-12-18-systems-redistribution-external-'+experiment)
    scoring = ROOT.with_name('2026-12-18-systems-redistribution-external-assessment')
    release = receipt(source/'issued/issued.json',pin)
    validate(experiment,release,lock,sha(scoring/'frozen.sha256'),sha(source/'frozen.sha256'))
    dest = ROOT/experiment/'predictions'
    signature = dict(study=812,experiment=experiment,synthetic=False,methods=METHODS,
                     nominee=PRIMARY,secondary=SECONDARY,acquisition=pin,lock=lock)
    if key=='join':
        return join(dest,signature)
    site,r,q = registered[key]
    member = site+'.npz'
    path = source/'issued'/member
    expected = release['files'][member]
    axis,raw = nested.read(path,expected)
    chrom = np.asarray(nested.serum.roster.reference().chromosome)[axis]
    check(axis,chrom,raw,r)
    home = dest/key
    fit(home,path,expected,q)
    preflight(ROOT,lock)
    require(sha(path)==expected,'Changed observations')
    return write(home/'issued.json',dict(signature,panel=key,files=inventory(home)))


if __name__=='__main__':
    print('Issued',execute(*sys.argv[1:]),flush=True)
