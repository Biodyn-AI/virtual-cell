"""1078. Extrapolate the unexpected part of growth responses and fit an aligned readout."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import solve as positive_solve
from scipy.linalg.blas import dsyrk
import torch
from scripts import growth1078_train as train
from scripts.growth1078_train import checked,digest,lock,records,write
from scripts import growth1039 as archive
from scripts import growth1063_issue as field
from scripts.growth1071_issue import canonical

TRAIN = 'abc7ff4a312faa63a8f7b08e96b2b4be5f8e1ec72881356eb71cc70b51abc349'
PRIOR = archive.ROOT/'2026-12-21-growth-1071'
PARENT = '2414ff9134838889e8e1b4afb90b995d937f982717f0a347ee38870ecd4702a6'
NAMES = [word+'1078' for word in ('scratch','shuffled','zero','viability','half','large','initial',
          'terminal','aligned','aligned_scratch','blend','blend_scratch','secant','unexpected')]
HISTORY = ['profile1071','tangent1063','neutral1063','twice1063','neutral1063+twice1063']


def models(root):
    proof = json.loads(checked(root/'training.json',TRAIN).read_text())
    lock(root,'train',proof['lock'])
    nets = {k:[] for k in (*train.ARMS,'viability')}
    for arm,group in nets.items():
        raw = arm=='viability'
        for seed in train.SEEDS:
            name = ('transfer' if raw else arm)+str(seed)+'.npz'
            net = train.fresh(seed)
            with np.load(checked(root/'models'/name,proof['files'][name])) as f:
                net.load_state_dict({k:torch.from_numpy(f[('pre_' if raw else '')+k]) for k in net.state_dict()})
            group.append(net.eval().requires_grad_(False))
    attention = []
    for seed in field.graph.SEEDS:
        state = field.source(field.graph.OUT,records.PRIOR,f'weights{seed}.npz')
        net = field.graph.Attention().double().eval().requires_grad_(False)
        net.load_state_dict({k:torch.from_numpy(state[k]) for k in net.state_dict()})
        attention.append(net)
    return nets,attention


def surface(nets,x,arm):
    return np.mean([train.predict(net,x,0 if arm=='viability' else 2) for net in nets[arm]],
                   axis=0,dtype=float)


def path(models,q,donor,expected,valid):
    """Differentiate the same attention model at both ends of a donor-specific path."""
    endpoints,slopes = [],[]
    for t in (0.,1.):
        a = torch.full((len(q),),t,dtype=q.dtype,requires_grad=True)
        z = expected+a[:,None,None,None]*(donor[...,6:]-expected)
        f = torch.cat([donor[...,:6],z],dim=-1)
        p = sum(model(q,f,valid,'full') for model in models)*(10./len(models))
        endpoints.append(p.detach().numpy())
        slopes.append(torch.autograd.grad(p.sum(),a)[0].numpy())
    return np.column_stack(endpoints+slopes)


def paths(packet,models,expected):
    donor = torch.from_numpy(packet['donor'])
    prior = torch.from_numpy(expected)
    out = []
    for j in range(0,len(packet['query']),192):
        ix = slice(j,j+192)
        ids = torch.from_numpy(packet['indices'][ix].astype('int64'))
        out.append(path(models,torch.from_numpy(packet['query'][ix]),donor[ids],prior[ids],ids>=0))
    return np.vstack(out)


def features(query,donor,indices,expected,query_surface):
    x = canonical(query)
    design = [x,query_surface]
    residual = donor[:,6:]-expected
    for ids in indices.transpose(1,0,2):
        ok = ids>=0
        uniform = ok/ok.sum(1,keepdims=True).clip(min=1)
        d = np.mean((donor[ids,:6]-query[:,None,:6])**2,axis=2)
        local = np.exp(-2.*np.minimum(d,20.))*ok
        local /= local.sum(1,keepdims=True).clip(min=1.e-30)
        grid = residual[ids].mean(2)
        z = residual[ids,4]
        center = (uniform*z).sum(1)
        spread = np.sqrt((uniform*(z-center[:,None])**2).sum(1))
        design.extend([ok.any(1),center,spread,(grid*uniform).sum(1),(grid*local).sum(1)])
    return np.column_stack(design)


def expand(x):
    i,j = np.triu_indices(x.shape[1])
    return np.column_stack([np.ones(len(x)),x,x[:,i]*x[:,j]])


def solve(x,y,w,width):
    # Accumulate one triangle of the weighted Gram matrix in small batches.
    target = np.clip(y,-20.,20.)
    penalty = np.full(x.shape[1],5000.)
    penalty[:1+width] = 500.
    penalty[0] = 50.
    weights,steps = w,[]
    for _ in range(4):
        gram = np.asfortranarray(np.diag(penalty))
        for start in range(0,len(x),1024):
            sl = slice(start,start+1024)
            scaled = np.ascontiguousarray(x[sl]*np.sqrt(weights[sl,None]))
            gram = dsyrk(1.,scaled.T,beta=1.,c=gram,overwrite_c=1)
        b = positive_solve(gram,x.T@(weights*target),assume_a='pos')
        weights = w*6./np.maximum(6.,abs(x@b-target))
        steps.append(b)
    return np.stack(steps)


def aligned(dev,held,y,rows,nets,arm,expected,reference):
    def design(p,e):
        return features(p['query'],p['donor'],p['indices'],e,surface(nets,canonical(p['query'])[:,:6],arm))
    x = design(dev,surface(nets,dev['donor'][:,:6],arm))
    center,scale = x.mean(0),x.std(0).clip(min=.1)
    w = len(x)/rows.pair.nunique()/rows.groupby('pair').pair.transform('size').to_numpy()
    beta = solve(expand(((x-center)/scale).clip(-4,4)),y,w,x.shape[1])
    held_x = (design(held,expected)-center)/scale
    delta = (expand(held_x.clip(-4,4))@beta[-1]).clip(-6,6)
    return reference+delta,dict(center=center,scale=scale,beta=beta)


def assemble(u,stats,baseline,aligned_full,aligned_scratch):
    z,scratch,shuffled,viability = .25*stats[:,:,2]+.75*stats[:,:,3]
    candidate = u+z
    return np.column_stack([u+scratch,u+shuffled,baseline,u+viability,u+.5*z,u+1.5*z,
                u+stats[0,:,2],u+stats[0,:,3],aligned_full,aligned_scratch,
                .9*candidate+.1*aligned_full,.9*(u+scratch)+.1*aligned_scratch,
                u+stats[0,:,1]-stats[0,:,0],candidate])


def earlier(site,ids):
    name = site+'.npz'
    receipt = json.loads(checked(PRIOR/'issued.json',PARENT).read_text())
    with np.load(checked(PRIOR/name,receipt['files'][name])) as f:
        np.testing.assert_array_equal(f['ids'],ids)
        previous = f['values'][:,-1]
    path = PRIOR.parent/'2026-12-21-growth-1063'
    meta = json.loads(checked(path/'issued.json',receipt['parent']).read_text())
    with np.load(checked(path/name,meta['files'][name])) as f:
        np.testing.assert_array_equal(f['ids'],ids)
        assert f['names'].tolist()==field.NAMES
        v = f['values']
        old = np.column_stack([previous,v[:,-1],v[:,3],v[:,4],(v[:,3]+v[:,4])*.5])
        return f['history'][:,1],.25*v[:,3]+.75*v[:,4],old,f['signal'][:,2]


def issue(root,pin):
    torch.set_num_threads(1)
    lock(root,'issue',pin)
    nets,attention = models(root)
    with archive.archived('consensus_linked','training.npz') as f:
        ids = f['ids']
        anchor = f['pred'].mean(1)
        np.testing.assert_array_equal(f['pred'][len(ids):],f['receiving'].mean(0))
    files = {}
    n = sum(v[0] for v in archive.base.SIZES.values())
    offsets = [0,n]
    for site,rows,test,y in archive.calibration():
        development,held = [records.packet(site,phase) for phase in ('development','held')]
        for i,(p,r) in enumerate([(development,rows),(held,test)]):
            sl = slice(offsets[i],offsets[i]+len(r))
            if i==0:
                np.testing.assert_array_equal(ids[sl],p['ids'])
            np.testing.assert_array_equal(r.center,p['ids'])
            np.testing.assert_allclose(anchor[sl],100.-25.*np.sinh(p['query'][:,10]),rtol=0.,atol=1.e-10)
            offsets[i] += len(r)
        ref = anchor[sl]
        u,baseline,history,full = earlier(site,test.center)
        saved,direct,signals = {},[],[]
        for arm in ('transfer','scratch','shuffled','viability'):
            expected = surface(nets,held['donor'][:,:6],arm)
            changes = paths(held,attention,expected)
            np.testing.assert_allclose(full,changes[:,1],atol=1.e-10,rtol=0.)
            signals.append(changes)
            if arm in ('transfer','scratch'):
                pred,params = aligned(development,held,y,rows,nets,arm,expected,ref)
                direct.append(pred)
                saved.update({arm+'_'+k:v for k,v in params.items()})
            print(site,arm,flush=True)
        stats = np.stack(signals)
        values = assemble(u,stats,baseline,*direct)
        assert values.shape==(len(test),len(NAMES)) and np.isfinite(values).all()
        file = root/(site+'.npz')
        with file.open('xb') as f:
            np.savez(f,values=values,names=NAMES,history=history,ids=held['ids'],
                     stats=stats,reference=ref,**saved)
        files[file.name] = digest(file)
    assert offsets==[n,len(anchor)] and n==len(ids)
    write(root/'issued.json',dict(study=1078,files=files,names=NAMES,history=HISTORY,
                                  lock=pin,training=TRAIN,parent=PARENT,plan=train.PLAN))


if __name__=='__main__':
    issue(Path(sys.argv[1]),sys.argv[2])
