"""1025. Recalibrate conditional rank distributions using withheld reference cells."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
import torch

from scripts import systems_protein_marginals as previous
from scripts.five_expected_rank_run import checked,check,read,write

net,prior = previous.net,previous.prior
ROOT = prior.BASE/'2026-12-19-systems-protein-marginals'
PROFILES = 'b118940a81c0ec2d1c0078c9177d03a63bb347519ff76e5d7faa568d6bbe41ab'
PLAN = 'c2e8d3a514fee237fcddc143e95f20ee6eac6900619a6049a936832ae6a31467'
old = previous.bank.parent
MODES = ('joint','displaced','no_states','midpoint','point')


def program(root):
    checked(prior.REPO/'docs/systems_protein_recalibration_plan.md',PLAN)
    return net.program(root)


def forward(model,z,references):
    """The 1020 network on 96 paired references plus 32 hidden references."""
    check(references.shape==(len(z),96,6) and z.shape==(len(z),128,25),'Masked labels')
    hidden = model.encode(z)
    start = model.initial(hidden)
    basis = model.basis(hidden).tanh()
    basis = basis-basis[:,:96].mean(1,keepdim=True)
    measured = net.ranks(references)-.5
    errors = measured-start[:,:96]
    wave = net.encode(measured,model.w)
    target = torch.cat([errors,errors.abs(),references>0,wave],2)
    mean = target.mean(1,keepdim=True)
    adjust = net.twin.update(basis[:,:96],basis[:,96:],target-mean)
    query = model.decode(torch.cat([hidden[:,96:],adjust,mean.expand_as(adjust)],2))
    baseline = start[:,96:]
    slope = .5-(torch.arange(8)+.5)/8
    logits = model.shape(query).reshape(len(z),-1,6,8)
    logits = logits+(baseline+adjust[:,:,:6]).unsqueeze(-1)*slope/slope.square().mean()
    lengths = .95*logits.softmax(-1)+.05/8
    return net.transform(lengths.cumsum(-1)[...,:-1].double(),True)


@torch.no_grad()
def mask(z,y,models):
    held = []
    check(y.shape==(len(z),128,6),'References only')
    for block in np.split(np.arange(128),4):
        remaining = np.setdiff1d(np.arange(128),block)
        out = [forward(m,z[:,np.r_[remaining,block]],y[:,remaining]) for m in models]
        held.append(tuple(np.mean([row[k].numpy() for row in out],axis=0) for k in (0,1)))
    return tuple(np.concatenate(cols,axis=1) for cols in zip(*held,strict=True))


def scores(y,r,u,q):
    blocks = y.reshape(-1,32,6)
    lo = ((rankdata(blocks,axis=1,method='min')-1)/32).reshape(y.shape)
    hi = (rankdata(blocks,axis=1,method='max')/32).reshape(y.shape)
    t = .5*(lo+hi)
    p = np.arange(1,8)/8
    coverage = np.clip((q-lo[...,None])/(hi-lo)[...,None],0.,1.)-p
    difference = ((t-u)**2-(t-r)**2)/.02
    return np.concatenate([coverage,difference[...,None],(t-r)[...,None],(t[...,None]<=q)-p],axis=-1)


def state(r,u,q):
    width = q[...,6]-q[...,0]-.75
    shared = np.broadcast_to(3*(r[...,None,:]-.5),(*r.shape,6))
    terms = np.stack([4*(r-u),4*width,4*(q[...,3]-r),8*(r-.5)*width],axis=-1)
    return np.concatenate([np.ones((*r.shape,1)),shared,terms],axis=-1)


def solve(x,target):
    # Remove the current person's products from the population sum for peers.
    check(len(x)>1 and x.shape[:3]==target.shape[:3],'Peer roster')
    z = x.swapaxes(1,2)
    a = z.swapaxes(-1,-2)@z/128
    b = z.swapaxes(-1,-2)@target.swapaxes(1,2)/128
    other = lambda t:(t.sum(0)-t)/(len(t)-1)
    penalty = .2*np.eye(z.shape[-1])
    return np.linalg.solve(a+penalty,b),np.linalg.solve(other(a)+penalty,other(b))


def corrections(y,reference,direct,ends):
    r,u,q = reference
    target = scores(y,r,u,q)
    z = state(r,u,q)
    shifted = np.roll(target.reshape(-1,32,6,16),1,axis=1).reshape(target.shape)
    local = solve(z,target)
    displaced = solve(z,shifted)
    constant = solve(z[...,:1],target)
    outputs = []
    for i,(r,u,q) in enumerate(zip(*(np.split(x,ends[:-1]) for x in direct),strict=True)):
        features = state(r,u,q)
        curve = np.concatenate([np.zeros_like(q[...,:1]),q,np.ones_like(q[...,:1])],axis=-1)
        widths = .5*(curve[...,2:]-curve[...,:-2])
        def changes(fit,mode):
            h = np.einsum('nmj,mjk->nmk',features[...,:fit.shape[-2]],fit[i])
            defects = h[...,9:] if mode=='midpoint' else h[...,:7]
            location = h[...,8] if mode=='point' else -(widths*defects).sum(-1)
            trust = (r-u)*np.tanh(h[...,7])
            return location,trust
        rows = []
        for mode,fit in zip(MODES,(local,displaced,constant,local,local),strict=True):
            rows.append(np.stack([*changes(fit[0],mode),*changes(fit[1],mode)]))
        outputs.append(np.stack(rows))
    return np.concatenate(outputs,axis=2)


def build(root):
    lock = program(root)
    note = previous.profile(ROOT,PROFILES)
    mask_note = read(checked(old.ROOT/'masked/issued.json',old.CACHE))
    models = []
    for seed,sha in zip(net.SEEDS,note['fits'],strict=True):
        fit = read(checked(ROOT/f'fit{seed}.json',sha))
        name = f'weights{seed}_balanced.npz'
        model = net.Network('balanced')
        with np.load(checked(ROOT/name,fit['files'][name])) as f:
            model.load_state_dict({k:torch.from_numpy(f[k]) for k in model.state_dict()})
        models.append(model.eval())
    folder = root/'profiles'
    folder.mkdir()
    files = {}
    for site,people in previous.source.site_map().items():
        name = site+'.npz'
        ids,z,y,ends = net.twin.example(people)
        r,q = mask(z[:,:128],y,models)
        with np.load(checked(old.ROOT/'masked'/name,mask_note['files'][name])) as f:
            np.testing.assert_array_equal(ids,f['ids'])
            np.testing.assert_array_equal(ends,f['ends'])
            u,shift = f['masked'][0],f['direct'][0]
        with np.load(checked(ROOT/'profiles'/name,note['files'][name])) as f:
            np.testing.assert_array_equal(ids,f['ids'])
            np.testing.assert_array_equal(ends,f['ends'])
            direct,knots = f['pred'][:,0].mean(0),f['knots'][0]
        extra = corrections(y.numpy(),(r,u,q),(direct,shift,knots),ends)
        check(extra.shape==(5,4,len(ids),6) and np.isfinite(extra).all(),'Reliability terms')
        files[name] = previous.save(folder/name,ids=ids,ends=ends,direct=direct,extra=extra,r=r,q=q)
        print(site,len(ids),flush=True)
    check(lock==program(root),'Source changed')
    return write(folder/'issued.json',dict(study=1025,source=PROFILES,masked=old.CACHE,
                 lock=lock,plan=PLAN,names=MODES,files=files))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(build(Path(sys.argv[1])))
