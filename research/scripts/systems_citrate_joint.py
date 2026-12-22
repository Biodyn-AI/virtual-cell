"""Study 878. Predict how matched tumors partition their measured total isotope label."""
import json
from pathlib import Path
import sys
import numpy as np

from scripts import repeat_citrate_carbon as carbon
from scripts import repeat_citrate_redistribution as base
from scripts import systems_citrate_joint_parent as prior
from scripts.repeat_citrate_proxy import combine
from scripts.systems_citrate_joint_parent import digest, require, REPO

PLAN = '346b5ba642bba7ddc9411a2b4ee9bc070c332bdee07e56994f179dad8f8af139'
PROTO = 'docs/repeat_systems_citrate_joint_plan.md'
CODE = ('scripts/systems_citrate_joint.py','tests/test_systems_citrate_joint.py','scripts/systems_citrate_joint_parent.py',
        'scripts/repeat_citrate_carbon.py','scripts/repeat_citrate_condensation.py',
        'scripts/repeat_citrate_proxy.py','scripts/repeat_citrate_within.py',
        'scripts/repeat_citrate_redistribution.py','models/citrate_condensation_v1.json')
CONTROLS = ['no_product','no_pair','no_precursor','no_bank','random_loss','shifted','ridge','direct']
NAMES = ['joint878/'+k for k in CONTROLS]+['joint878']


def templates(x,g,extra,positions):
    """P(positive citrate count) and P(product count | citrate count) by specimen."""
    pyruvate,aspartate,glutamine = extra
    precursors = np.column_stack((combine(x[:,:4],pyruvate),combine(x[:,4:9],aspartate),x[:,9]))
    table = carbon.carbon_map(carbon.joint(precursors),positions)
    mass = table.sum(2)
    # No support for a source count means its conditional probability is undefined.
    # For such rows, retaining a label is determined by uniform single-carbon loss.
    fallback = np.diag(np.arange(1.,7.)/6.)+np.diag(np.arange(5.,0.,-1)/6.,1)
    transition = np.divide(table,mass[:,:,None],out=np.broadcast_to(fallback,table.shape).copy(),
                           where=mass[:,:,None]>0.)
    return mass,transition,combine(g,glutamine)


def condition(start,transition,profile):
    """One conditional update. Preserve the modeled share with no surviving label."""
    joint = start[:,:,None]*transition
    positive = joint[:,:,1:]
    total = positive.sum(1)
    signal = np.where(total>0,profile[:,1:],0.)
    observed = signal.sum(1,keepdims=True)
    # If disjoint supports preclude any update, retain the input distribution.
    ratio = np.divide(signal,total,out=np.zeros_like(total),where=total>0.)
    weighted = (positive*ratio[:,None]).sum(2)
    proposed = joint[:,:,0]+weighted*total.sum(1,keepdims=True)/np.where(observed>0,observed,1.)
    return np.where(observed>0,proposed,start)


def contexts(x,g,extra,d,k,reference):
    """Only non-tumor citrate labels enter. Retain aligned features for paired tumors."""
    rows = np.flatnonzero(k & np.isin(d,np.unique(d[~k])))
    require(len(rows)>0 and k.dtype==bool,'Missing matched tumors')
    known = reference[~k]/(1.-x[~k,9,None])
    require(np.isfinite(known).all() and np.allclose(known.sum(1),1.,atol=1.e-10,rtol=0.),
            'Unmatched reference totals')
    def avg(v):
        return np.stack([np.mean(v[d[~k]==j],0) for j in d[rows]])
    out = []
    for positions in (4,6):
        prior_mass,transition,observed = templates(x,g,extra,positions)
        direct = condition(prior_mass,transition,observed)
        out.extend((prior_mass[rows],transition[rows],observed[rows],direct[rows],
                    avg(known-direct[~k]),avg(direct[~k]-prior_mass[~k]),avg(known-prior_mass[~k])))
    return tuple(out)


def chemical_features(start,context,mode):
    proxy,t,s,direct,neighbor,contrast,blind = context
    update = condition(start,t,s)-start
    fields = [update] if mode!='no_product' else []
    if mode!='no_precursor':
        fields.append(proxy-start)
    if mode!='no_pair':
        if mode=='no_product':
            fields.append(blind)
        else:
            fields.extend((neighbor,direct-proxy-contrast))
    return fields


def design(start,bank,context,mode,train,uniform):
    fields = chemical_features(start,context,mode)
    blocks = [bank if mode!='no_bank' else bank[:,:,-6:]]
    for field in fields:
        scale = max(1.e-6,np.sqrt(uniform@(field[train]**2).sum(1)))
        z = field/scale
        # Most weight is shared across counts. Departures have a smaller prior scale.
        shared = z@base.H
        specialized = z[:,None,:]*base.H[None]
        block = np.concatenate((.45*shared[:,:,None],.25*specialized),2)
        if mode=='shifted':
            block[train] = np.roll(block[train],1,axis=0)
        blocks.append(block)
    return np.concatenate(blocks,axis=2)


def predict(d,nested,outer,truth,context,held):
    """Use one donor's outer estimates and strictly nested estimates everywhere else."""
    train = ~held
    require(held.dtype==bool and held.shape==d.shape and len(np.unique(d[held]))==1
            and not np.intersect1d(d[held],d[train]).size and len(np.unique(d[train]))>=3
            and truth.shape==(len(d),6) and nested.shape==outer.shape==(len(d),6,6)
            and np.isnan(nested[held]).all() and np.isnan(truth[held]).all(),'Invalid exclusions')
    profiles = np.where(held[:,None,None],outer,nested)
    mass = profiles[:,0].sum(1)
    observed = truth[train]
    require(np.isfinite(profiles).all() and profiles.min()>=0 and mass.min()>0 and observed.min()>=0
            and np.max(abs(profiles.sum(2)-mass[:,None]))<1.e-10
            and np.max(abs(observed.sum(1)-mass[train]))<1.e-10,'Mismatched mass')
    _,ids,count = np.unique(d[train],return_inverse=True,return_counts=True)
    uniform = 1./(count[ids]*len(count))
    w = uniform*mass[train]/(uniform@mass[train])
    anchor = base.choice(profiles[train],d[train],observed)
    shares = profiles/mass[:,None,None]
    start = np.einsum('ijk,j->ik',shares,anchor)
    r = observed/mass[train,None]-start[train]
    delta = shares-shares.mean(1,keepdims=True)
    scale = max(1.e-6,np.sqrt(uniform@(delta[train]**2).sum((1,2))))
    unit = max(1.e-6,np.sqrt(uniform@(r*r).mean(1)))
    old = base.design(np.column_stack((delta.reshape(len(d),-1)/scale,np.full(len(d),.5))),'diagonal')
    predictions,gradient,replay = [],0.,0.
    for arm in ['original',*CONTROLS,'joint']:
        if arm=='direct':
            estimates = context[3][held]
        else:
            packet = context[7:] if arm=='random_loss' else context[:7]
            x = old if arm=='original' else design(start,old,packet,arm,train,uniform)
            b,g,e = base.solve_fit(x[train],r/unit,w,.25,arm=='ridge',arm=='joint')
            gradient,replay = max(gradient,g),max(replay,e)
            estimates = base.project(start[held]+unit*(x[held]@b))
        predictions.append(mass[held,None]*estimates)
    original = predictions[0]
    return np.stack(predictions[1:]),dict(anchor=anchor.tolist(),baseline=original.tolist(),
                                        gradient=gradient,replay=replay)


def stamp():
    return {f:digest(REPO/f) for f in CODE}


def panel(site,root,parent,receipt,chain):
    d,k,m,_,truth,roster,_,visible,people,rows = parent.inspect_site(site,chain)
    x,donors,tumors,g,extra = visible
    np.testing.assert_array_equal(d,donors)
    np.testing.assert_array_equal(k,tumors)
    np.testing.assert_array_equal(rows,np.flatnonzero(k & np.isin(d,np.unique(d[~k]))))
    require(roster==receipt['sites'][site]['roster'],'Roster mismatch')
    reference = np.full_like(truth,np.nan)
    reference[~k] = truth[~k]
    context = contexts(x,g,extra,d,k,reference)
    with np.load(parent.ROOT/(site+'_pred.npz')) as src:
        require(src['ingredients'].tolist()==parent.INGREDIENTS and str(src['roster'])==roster,
                'Wrong nested estimators')
        np.testing.assert_array_equal(src['rows'],rows)
        nested,outer = src['training'],src['outer']
        pairs = src['weights'][:,src['names'].tolist().index('cancel/pair')]
    folder = root.parent/'2026-12-18-citrate-543'
    require(digest(folder/'issued.json')=='fadc85f13c593a50a69d874c3f221f32403fbd817b408a06e51f1c3120d23c88',
            'Original correction changed')
    baseline = json.loads((folder/'issued.json').read_bytes())['sites'][site]
    archive = folder/(site+'_pred.npz')
    require(digest(archive)==baseline['pred'] and roster==baseline['roster'],'Invalid baseline')
    with np.load(archive) as src:
        np.testing.assert_array_equal(src['rows'],rows)
        original = src['pred'][src['names'].tolist().index('redistribute/diagonal')]
    out = np.full((len(NAMES),len(rows),6),np.nan)
    checks = []
    for i,person in enumerate(people):
        held = d[rows]==person
        masked = np.full((len(rows),6),np.nan)
        masked[~held] = truth[rows[~held]]
        p,info = predict(d[rows],nested[i],outer,masked,context,held)
        np.testing.assert_array_equal(info['anchor'],pairs[i])
        gap = np.max(abs(np.asarray(info['baseline'])-original[held]))
        require(gap<1.e-10,'Failed same-channel replay')
        out[:,held] = p
        checks.append(dict(index=i,n=int(held.sum()),baseline_gap=float(gap),
                           gradient=info['gradient'],replay=info['replay']))
    require(np.isfinite(out).all() and out.min()>=0 and np.max(abs(out.sum(2)-m[rows]))<1.e-12,
            'Invalid predicted composition')
    path = root/(site+'_pred.npz')
    with path.open('xb') as f:
        np.savez(f,pred=out,names=NAMES,rows=rows,roster=roster)
    return dict(roster=roster,rows=len(rows),donors=len(people),checks=checks,file=digest(path))


def issue(root):
    code = stamp()
    frozen = {line[66:]:line[:64] for line in (root/'program.sha256').read_text().splitlines()}
    require(frozen=={**code,PROTO:PLAN} and digest(REPO/PROTO)==PLAN,'Unexpected program')
    parent,receipt,chain = prior.source(root.parent,'fits')
    panels = {}
    for site in prior.SITES:
        panels[site] = panel(site,root,parent,receipt,chain)
        print(site,panels[site]['rows'],panels[site]['donors'],flush=True)
    require(stamp()==code and sum(v['rows'] for v in panels.values())==212,'Incomplete issuance')
    path = root/'issued.json'
    with path.open('x') as out:
        json.dump(dict(study=878,plan=PLAN,code=code,methods=NAMES,parent=prior.RELEASE,
                       sites=panels),out,indent=2,allow_nan=False)
    print('Issued',digest(path),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
