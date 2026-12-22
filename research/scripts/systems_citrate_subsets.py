"""888. Refit conditional ridge on every subset of the tissue-specific measurements."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.linalg import solve
from scripts import systems_citrate_auxiliary as model
from scripts.systems_citrate_auxiliary_test import checked,record
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

PLAN = '57f4b40d7e646a4d6fb7a57bc96cd26b6b98117d40fc33a99be677f0575274b3'
PREV = 'ea7a421fd15e2aea2ac9f15162a0e8607e6127c45294f8b6ea718e1377ed7b8c'
FOLDER = '2026-12-19-systems-citrate-auxiliary'
CODE = ('scripts/systems_citrate_subsets.py','scripts/systems_citrate_subsets_score.py',
        'tests/test_systems_citrate_subsets.py','scripts/systems_citrate_auxiliary_test.py',*model.CODE)
CONTROLS = ['subset888/'+k for k in ('low','high','mean','empty','complete','pg')]


def masks(keys):
    return [tuple(k for j,k in enumerate(keys) if i>>j&1) for i in range(2**len(keys))]


def probabilities(n,p):
    return np.array([p**i.bit_count()*(1-p)**(n-i.bit_count()) for i in range(2**n)])


def ridge(x,train,w,r):
    a,b = x[train],x[~train]
    mu = w@a
    scale = np.maximum(1.e-6,np.sqrt(w@((a-mu)**2)))
    z = np.clip((np.vstack([a,b])-mu)/scale,-5.,5.)
    kernel = 1.+z@z[:len(a)].T/z.shape[1]
    pred = kernel[len(a):]@solve(kernel[:len(a)]+np.diag(.04/w),r,assume_a='pos')
    features = np.column_stack([np.ones(len(z)),z/np.sqrt(z.shape[1])])
    u = features[:len(a)]
    coef = solve((u.T*w)@u+.04*np.eye(u.shape[1]),(u.T*w)@r,assume_a='pos')
    gap = abs(pred-features[len(a):]@coef).max()
    require(gap<1.e-10,'Dual and primal predictions differ')
    return pred,gap


def aligned(root,site,latest):
    parent = root.parent
    meta = record(parent/'2026-12-17-citrate-416/issued.json',
                  'cd4fa3b10c82b9ff8fbfd44b789d5cdc81c04201886ccbe84fed310b8105ebe5')
    paths = {Path(p).name:checked(Path(p),pin) for p,pin in meta['panels'][site]['sources'].items()}
    old = parent/'2026-12-17-citrate-carbon'
    ledger = checked(old/'historical.sha256','12a58221711d1061552da74f8db1e40c438b7922a15e19a48816576cfef1cb7a')
    pins = dict(row.split('  ',1)[::-1] for row in ledger.read_text().splitlines())
    proxy = parent/'2026-12-17-citrate-proxy'
    extra = record(proxy/'visible.json',model.VISIBLE)['panels'][site]
    with np.load(checked(parent/FOLDER/(site+'_visible.npz'),latest['inputs'])) as archive:
        ids,rows = archive['ids'],archive['rows']
        raw = {k:archive[k] for k in model.LAYOUT[site]}
    def ix(f):
        keys = f['ids'].tolist()
        assert len(keys)==len(set(keys))
        return [keys.index(i) for i in ids]
    with np.load(paths[site+'_inputs.npz']) as f:
        pos = ix(f)
        x,d,k = f['x'][pos],f['donors'][pos],f['kind'][pos]=='tumor'
    with np.load(paths[site+'_observed.npz']) as f:
        truth = f['truth'][ix(f)]
        np.testing.assert_array_equal(x[:,9],truth[:,0])
    with np.load(checked(old/(site+'_visible.npz'),pins[site+'_visible.npz'])) as f:
        np.testing.assert_array_equal(f['x'][ix(f)],x)
        g = f['g'][ix(f)]
    with np.load(checked(proxy/(site+'_extra.npz'),extra['extra'])) as f:
        rest = tuple(f[label][ix(f)] for label in ('pyruvate','aspartate','glutamine'))
    y = truth[:,1:]
    reference = y.copy()
    reference[k] = np.nan
    # Subset order is tied to the measured profile identities in each tissue.
    designs = {}
    for include in masks(raw):
        subset = {key:raw[key] for key in include}
        _,z = model.inputs(x,g,rest,subset,d,k,rows,reference)
        designs[include] = z
    return d[rows],y[rows],rows,designs


def estimate(held,d,nested,outer,outcome,designs):
    tr = ~held
    require(np.isnan(nested[held]).all() and np.isnan(outcome[held]).all() and
            not np.intersect1d(d[held],d[tr]).size,'Invalid donor split')
    bank = np.where(held[:,None,None],outer,nested)
    m = bank[:,0].sum(1)
    _,key,count = np.unique(d[tr],return_inverse=True,return_counts=True)
    w = m[tr]/count[key]
    w /= w.sum()
    anchor = model.base.choice(bank[tr],d[tr],outcome[tr])
    profiles = bank/m[:,None,None]
    start = np.einsum('ijk,j->ik',profiles,anchor)
    r = outcome[tr]/m[tr,None]-start[tr]
    output = []
    gaps = []
    for z in designs.values():
        shift,gap = ridge(np.column_stack([z,profiles.reshape(len(d),-1),start]),tr,w,r)
        output.append(m[held,None]*model.base.project(start[held]+shift))
        gaps.append(gap)
    return np.stack(output),max(gaps)

def panel(root,site,latest):
    d,y,rows,designs = aligned(root,site,latest)
    previous = root.parent/'2026-12-18-citrate-512'
    record512 = record(previous/'issued.json','aebad2448d5744929c59cbd5189b557af6a0e560bad75e5b0b75a53a1cfe3d50')
    record512 = record512['sites'][site]
    roster = latest['roster']
    require(record512['roster']==roster,'Wrong panel')
    with np.load(checked(previous/(site+'_pred.npz'),record512['pred'])) as f:
        np.testing.assert_array_equal(rows,f['rows'])
        nested,outer = f['training'],f['outer']
    parent = root.parent/'2026-12-18-citrate-543'
    receipt = record(parent/'issued.json','fadc85f13c593a50a69d874c3f221f32403fbd817b408a06e51f1c3120d23c88')
    with np.load(checked(parent/(site+'_pred.npz'),receipt['sites'][site]['pred'])) as f:
        np.testing.assert_array_equal(rows,f['rows'])
        anchor = f['pred'][f['names'].tolist().index('redistribute/diagonal')]
    with np.load(checked(root.parent/FOLDER/(site+'_pred.npz'),latest['file'])) as f:
        np.testing.assert_array_equal(rows,f['rows'])
        complete = f['pred'][f['names'].tolist().index('aux886/ridge')]
    prediction = np.full((len(designs),len(y),6),np.nan)
    gaps = []
    for i,person in enumerate(np.unique(d)):
        held = d==person
        masked = y.copy()
        masked[held] = np.nan
        prediction[:,held],gap = estimate(held,d,nested[i],outer,masked,designs)
        gaps.append(gap)
    delta = abs(prediction[-1]-complete).max()
    require(delta<1.e-11 and len(gaps)==latest['donors'],'Changed full prediction')
    n = len(model.LAYOUT[site])
    def blend(p):
        return .65*p+.35*anchor
    low,full,high = [np.einsum('i,ijk->jk',probabilities(n,p),prediction) for p in (.25,.5,.75)]
    np.testing.assert_allclose(full,prediction.mean(0),atol=1.e-14)
    require(min(abs(blend(full)-anchor).max(),abs(full-complete).max())>1.e-10,'Degenerate subset model')
    names = ['subset888/set/'+('+'.join(q) or 'none') for q in list(designs)[:-1]]
    names += CONTROLS+['subsets888']
    pg = prediction[list(designs).index(('pg',))]
    controls = [low,high,full,blend(prediction[0]),blend(complete),blend(pg),blend(full)]
    estimates = np.concatenate([prediction[:-1],np.stack(controls)])
    require(np.isfinite(estimates).all() and estimates.min()>=0 and
            abs(estimates.sum(2)-anchor.sum(1)).max()<1.e-12,'Invalid issued totals')
    path = root/(site+'_pred.npz')
    with path.open('xb') as f:
        np.savez(f,names=names,pred=estimates,rows=rows,roster=roster)
    return dict(file=digest(path),individuals=names,measurements=list(model.LAYOUT[site]),
                donors=len(gaps),rows=len(y),roster=roster,primal_gap=max(gaps),complete_gap=delta)


def issue(root):
    code = {k:digest(REPO/k) for k in CODE}
    plan = 'docs/repeat_systems_citrate_subsets_plan.md'
    require(__debug__ and digest(REPO/plan)==PLAN and
            {line[66:]:line[:64] for line in (root/'program.sha256').read_text().splitlines()}==
            {**code,plan:PLAN},'Invalid program')
    earlier = record(root.parent/FOLDER/'issued.json',PREV)
    panels = {}
    for site in SITES:
        panels[site] = panel(root,site,earlier['sites'][site])
        print(site,panels[site]['primal_gap'],panels[site]['complete_gap'],flush=True)
    file = root/'issued.json'
    with file.open('x') as out:
        json.dump(dict(plan=PLAN,code=code,study=888,previous=PREV,sites=panels),out,indent=2,allow_nan=False)
    print(digest(file))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
