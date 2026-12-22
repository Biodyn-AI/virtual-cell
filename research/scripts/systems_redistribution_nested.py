"""Study 804. Fit the innermost layer of the historical three-input comparison."""
from pathlib import Path
import sys
import time

import numpy as np

from scripts import systems_regional as regional
from scripts import systems_serum_split as split
from scripts import systems_serum_test as serum
from scripts import systems_three_rotations as source
from scripts.systems_serum_reader import BASE, REPO, receipt, require
from scripts.systems_serum_test import normal_pressure, sha, write

PLAN = 'docs/repeat_systems_redistribution_nested_plan.md'
PLAN_PIN = '8dbfc71566a48f706931064a1eedca682ca87acfc2bfec5eb3686e02c34ee019'
SCRIPT = 'scripts/systems_redistribution_nested.py'
ROOT = BASE/'2026-12-18-systems-redistribution-nested'
SNAPSHOT = BASE/'2026-12-18-systems-three-rotations'
LOCK = 'd1025ea239b383c6c64ee464ef682b407ab16104d0216c7bfa8355f716e4ca7c'
INPUTS = {
    'serum': (serum.PRIVATE,'cdf2dc2f0f98e249d8f9f60353371938234deab65f07c1bad874831d34f3e9b4'),
    'oxygen': (BASE/'2026-12-18-systems-oxygen-frozen-data',
               'a4d5cc9e8220bbbdc62311987cc3d23cbaa19739e4ff4c140d3562abc8b2d8e3'),
    'drug': (BASE/'2026-12-18-systems-redistribution-acquisition/issued',
             'b410cacff6be787efa964e2b430c9c3e365ec7b477c77a2cbf08dc53d5d7ba76')}
PANELS = {f'{tag}_{site}_{scale}': (tag,site,q)
          for tag,first in [('serum','Trento'),('oxygen','Barcelona'),('drug','Colorado')]
          for site in [first,'Karolinska'] for scale,q in [('primary',.1),('sensitivity',1.)]}
LABELS = [*regional.HISTORY,*regional.EXPERTS,
          *(mode+'_'+k for mode in ('core','full') for k in regional.model.COMPONENTS)]


def read(path,pin):
    require(sha(path)==pin,'Changed input matrix')
    with np.load(path) as f:
        axis,raw = f['common'],f['raw']
    require(axis.ndim==1 and axis.dtype.kind in 'iu' and 0<len(axis)<=19301
            and np.all(axis[1:]>axis[:-1]) and 0<=axis[0]<=axis[-1]<19301
            and raw.ndim==4 and raw.shape[:3]==(len(axis),2,2),'Different gene inventory')
    return axis,raw


def partition(raw,chrom,groups,k,q):
    """Only one training group. Subdivide its chromosomes for the recovery nuisance fit."""
    require(q in (.1,1.) and k in range(4) and raw.ndim==4 and raw.shape[-1] in (2,3,4)
            and raw.shape[:3]==(len(chrom),2,2) and np.isfinite(raw).all() and (raw>=0).all()
            and np.array_equal(groups,split.split_axis(chrom)),'Invalid panel or chromosome split')
    train,test = np.flatnonzero(groups==k),np.flatnonzero(groups!=k)
    parts = split.split_axis(chrom[train])
    counts = raw[train]
    median = split._scale(counts)
    targets,_ = split._target(counts,median,q)
    packet = dict(indices=train,x=split._features(counts[:,0],median[0],q),labels=targets)
    return packet,test,parts,split._features(raw[test,0],median[0],q)


def estimate(raw,priors,extended,attrs,groups,k,q):
    chrom = priors['chromosome']
    packet,test,parts,pairs = partition(raw,chrom,groups,k,q)
    idx,x,labels = packet['indices'],packet['x'],packet['labels']
    blocks = priors['blocks'].copy()
    blocks['permuted'] = serum.baselines.shuffle(blocks['source'],chrom)
    old = serum.baselines.fit_experts(idx,x,labels,blocks,priors['graph'],'no_estradiol')
    posterior = serum.posterior.fit(idx,parts,x,labels['y'],extended,'posterior')
    neural = regional.model.fit(packet,attrs,blocks['source'])
    views = []
    for j in range(pairs.shape[1]):
        pair = pairs[:,j]
        history = old(test,pair,j)
        previous = np.column_stack([history[name] for name in regional.HISTORY])
        predictions = neural(test,pair,j)
        views.append(np.column_stack((previous,posterior(test,pair,j),
                                      predictions['core'],predictions['full'])))
    values = np.stack(views,axis=1)
    require(values.shape==(*pairs.shape[:2],len(LABELS)) and np.isfinite(values).all(),
            'Missing forecast')
    return dict(train=idx,indices=test,parts=parts,values=values)


def worker(path,pin,dest,q,trial):
    require(REPO==SNAPSHOT/'snapshot' and sys.flags.isolated,'Use the isolated worker')
    axis,raw = read(path,pin)
    priors,extended,_ = serum.features(axis)
    chrom = priors['chromosome']
    groups = split.split_axis(chrom)
    attrs = regional.attributes(axis,np.asarray(serum.roster.reference().genes))
    dest.mkdir()
    with (dest/'axis.npz').open('xb') as f:
        np.savez_compressed(f,common=axis,chromosome=chrom,groups=groups,
                            support=priors['blocks']['source'][:,0])
    for k in range(1 if trial else 4):
        normal_pressure()
        start = time.monotonic()
        part = estimate(raw,priors,extended,attrs,groups,k,q)
        if trial:
            changed = raw.copy()
            changed[groups!=k,1] += 800
            changed[groups!=k,0,:,1:] += 300
            repeat = estimate(changed,priors,extended,attrs,groups,k,q)
            np.testing.assert_array_equal(part['values'][:,0],repeat['values'][:,0])
            require(np.any(part['values'][:,1:]!=repeat['values'][:,1:]),'Inactive check')
        with (dest/f'{k}.npz').open('xb') as f:
            np.savez_compressed(f,**part)
        print(dest.name,k,len(part['indices']),round(time.monotonic()-start,1),flush=True)
    return write(dest/'issued.json',dict(study=804,plan=PLAN_PIN,source=LOCK,script=sha(Path(__file__)),
                 input=pin,trial=trial,q=q,labels=LABELS,files=serum.inventory(dest)))


def execute(dest,key,digest):
    """Use a separate new directory for the synthetic replay and every historical panel."""
    script = REPO/SCRIPT
    require(sha(script)==digest and sha(REPO/PLAN)==PLAN_PIN,'Source or plan drift')
    if key=='trial':
        path,q = dest/'fixture.npz',.1
        pin = sha(path)
    else:
        tag,site,q = PANELS[key]
        home,original = INPUTS[tag]
        info = receipt(home/'issued.json',original)
        path = home/f'{site}.npz'
        pin = info['files'][path.name]
    source.launch(SNAPSHOT,LOCK,script,digest,path,pin,dest/key,q,int(key=='trial'))
    return sha(dest/key/'issued.json')


if __name__=='__main__':
    if sys.flags.isolated:
        path,pin,dest,q,trial = sys.argv[1:]
        digest = worker(Path(path),pin,Path(dest),float(q),bool(int(trial)))
    else:
        key,version = sys.argv[1:]
        digest = execute(ROOT/'fits',key,version)
    print('Issued',digest,flush=True)
