"""Study 797. Apply the full historical RNA redistribution field to two independent sites."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from scripts import systems_three_rotations as rotations
from scripts import systems_redistribution_profiles as issue
from scripts.systems_serum_reader import BASE, REPO, receipt, require
from scripts.systems_serum_test import inventory, normal_pressure, sha, verify, write

PLAN = 'd2aa8a0f38cd7420bb821fd22eeb7269efb78e2957b5345010a215c724b5f67d'
ACQUISITION = '13c5f466554092351ef3b163c9f3f873fafb9f47cb4bfc8a9c81c66b59ac62cc'
SOURCE = BASE/'2026-12-18-systems-redistribution-acquisition'
HISTORY = BASE/'2026-12-18-systems-three-rotations'
EARLIER = 'd1025ea239b383c6c64ee464ef682b407ab16104d0216c7bfa8355f716e4ca7c'
WORKER = 'scripts/systems_redistribution_legacy.py'
NOMINEE = issue.NOMINEE
PAIR = '50%:regional_core+regional_mixed'
METHODS = issue.METHODS
PANELS = {site+'_'+setting:(site,q) for setting,q in [('primary',.1),('sensitivity',1.)]
          for site in ('Colorado','Karolinska')}
SPLIT = 'scripts/systems_serum_split.py'
SPLIT_PIN = 'b94c0be539ac7121cb7e28ef54907cd63879ff78eeb992cacee700dbf3f4cb92'


def stamp():
    paths = (WORKER,rotations.SCRIPT,'scripts/systems_redistribution_forecast.py',
             'tests/test_systems_redistribution_forecast.py')
    return {**issue.stamp(),**{k:sha(REPO/k) for k in paths}}


def check(axis,raw):
    require(axis.ndim==1 and axis.dtype.kind in 'iu' and 10000<=len(axis)<=19301
            and axis[0]>=0 and axis[-1]<19301 and np.all(axis[1:]>axis[:-1])
            and raw.shape==(len(axis),2,2,3) and np.isfinite(raw).all() and (raw>=0.).all(),
            'Unexpected input axis or observations')


def split_file():
    return HISTORY/'snapshot'/SPLIT


def check_overlay(dest):
    """Only permit the 792 replicate guard. Every other module stays in the source tree."""
    root = dest/'overlay'
    require(inventory(root)=={SPLIT:SPLIT_PIN} and not any(p.is_symlink() for p in root.rglob('*'))
            and sha(split_file())==SPLIT_PIN,'Invalid compatibility source')


def verify_bank(path,original,axis):
    with np.load(path) as f,np.load(original) as before:
        np.testing.assert_array_equal(f['common'],axis)
        np.testing.assert_array_equal(f['groups'],issue.split.split_axis(f['chromosome']))
        for k in ('common','chromosome','groups'):
            np.testing.assert_array_equal(f[k],before[k])
        np.testing.assert_array_equal(f['labels'],METHODS)
        np.testing.assert_array_equal(before['labels'],METHODS[:173])
        v = f['predictions']
        require(v.shape==(185,len(axis),3) and np.isfinite(v).all(),'Incomplete bank')
        np.testing.assert_array_equal(v[:173],before['predictions'])


def fit(dest,home,path,pin,q):
    """The 173 previous estimates come from the same raw site packet as the 12 additions."""
    check_overlay(dest)
    require(Path(issue.split.__file__).resolve()==dest/'overlay'/SPLIT,'Incorrect split module')
    require(sha(path)==pin,'Changed assay')
    with np.load(path) as f:
        axis,raw = f['common'],f['raw']
    normal_pressure()
    prior = home/'prior'
    home.mkdir(parents=True)
    rotations.launch(HISTORY,EARLIER,REPO/WORKER,sha(REPO/WORKER),path,pin,q,prior)
    baseline = json.loads((prior/'issued.json').read_bytes())
    require(baseline['study']==792 and baseline['lock']==EARLIER and baseline['q']==q
            and baseline['methods']==METHODS[:173],'Changed previous estimators')
    verify(prior,baseline['files'])
    normal_pressure()
    issue.predict(home,raw,axis,q,prior)
    verify_bank(home/'forecasts.npz',prior/'forecasts.npz',axis)
    return sha(prior/'issued.json')


def release(dest,pin):
    from scripts import systems_redistribution_acquisition as protocol
    note = receipt(SOURCE/'issued/issued.json',pin)
    require(note['study']==796 and note['synthetic'] is False
            and note['plan']==ACQUISITION and note['code']==protocol.stamp()
            and note['lock']==sha(SOURCE/'frozen.sha256')
            and note['locks']=={'797':sha(dest/'frozen.sha256'),
                                '798':sha(dest.with_name('2026-12-18-systems-redistribution-assessment')/'frozen.sha256')},
            'Invalid acquired release')
    return note

def execute(dest,key,pin):
    check_overlay(dest)
    code = stamp()
    require(sha(dest/'plan.md')==PLAN and sha(REPO/'docs/repeat_systems_redistribution_forecast_plan.md')==PLAN
            and json.loads((dest/'program.json').read_bytes())==code,'Unregistered program')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = release(dest,pin)
    signature = dict(study=797,plan=PLAN,code=code,acquisition=pin,methods=METHODS,
                     nominee=NOMINEE,pair=PAIR,synthetic=False,baseline=EARLIER,overlay=SPLIT_PIN)
    root = dest/'predictions'
    if key=='join':
        files,panels = {},{}
        axis = None
        for panel in PANELS:
            folder = root/panel
            panels[panel] = sha(folder/'issued.json')
            note = receipt(folder/'issued.json',panels[panel])
            require(all(note[k]==v for k,v in signature.items()) and note['panel']==panel,
                    'Unexpected panel receipt')
            verify(folder,note['files'])
            path = folder/'forecasts.npz'
            if axis is None:
                with np.load(path) as f:
                    axis = f['common']
            verify_bank(path,folder/'prior/forecasts.npz',axis)
            files[panel+'/forecasts.npz'] = sha(path)
        return write(root/'issued.json',dict(**signature,files=files,panels=panels))
    site,q = PANELS[key]
    member = site+'.npz'
    path = SOURCE/'issued'/member
    expected = source['files'][member]
    require(sha(path)==expected,'Wrong laboratory')
    with np.load(path) as f:
        check(f['common'],f['raw'])
    folder = root/key
    prior = fit(dest,folder,path,expected,q)
    require(code==stamp() and release(dest,pin)==source,'Inputs changed during fitting')
    return write(folder/'issued.json',dict(**signature,panel=key,prior=prior,files=inventory(folder)))


if __name__=='__main__':
    print('Issued',execute(Path(sys.argv[1]).resolve(),*sys.argv[2:]),flush=True)
