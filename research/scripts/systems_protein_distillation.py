"""1005. Condition the variation among strong protein forecasts on paired measurements."""
from itertools import product
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
from scripts import systems_protein_orderflow as parent
from scripts.five_expected_rank_run import checked, check, read, write

source,prior,base,save = parent.source,parent.prior,parent.base,parent.save
ROOT = prior.BASE/'2026-12-19-systems-protein-specialists'
START = prior.BASE/'2026-12-19-systems-protein-orderflow'
PLAN = 'aa96b9ef92ca934b9c39eae4a253e2a67d3254b4ad693a42ca4ebf69ffab61ae'
ISSUE = '56d846503b534d5a17b1b6388b6f8b97717fca7071d0cecd0abcf7f63bfcc02e'
CENTER = 'b46a21bab5acb0784e54f1aa074ff1c3460172889b4917fd2b4401fd0c4df148'
CACHE = parent.CACHE
MODES = ('joint','center','shared','personal','cycle','no_offset','equal','single','weak','strong')
NAMES = ['distillation1005']+['distillation1005/'+k for k in MODES[1:]]
REQUIRED = ['full','previous','specialists997',*[NAMES[j] for j in (1,2,3,4,6,7)]]


def program(root):
    checked(prior.REPO/'docs/systems_protein_distillation_plan.md',PLAN)
    return parent.program(root)


def winners(grams,mode='joint'):
    """Rows are sparse convex teacher coefficients. Repeated selections retain mass."""
    n = grams.shape[1]
    check(grams.shape==(4,n,n),'Training sites')
    i,j = np.triu_indices(n,1)
    a = np.tile([.25,.5,.75],len(i))
    i,j = i.repeat(3),j.repeat(3)
    risk = grams.diagonal(axis1=1,axis2=2)
    if mode!='single':
        mixed = a*a*risk[:,i]+(1-a)**2*risk[:,j]+2*a*(1-a)*grams[:,i,j]
        risk = np.column_stack((risk,mixed))
    grid = [[2]*4] if mode=='equal' else [u for u in product(range(9),repeat=4) if sum(u)==8]
    risk = risk/risk.min(axis=1,keepdims=True)
    order = np.concatenate([np.argsort(u@risk,kind='stable')[:16] for u in np.asarray(grid)])
    teachers = np.zeros((len(order),n))
    t = np.flatnonzero(order<n)
    teachers[t,order[t]] = 1.
    t = np.flatnonzero(order>=n)
    idx = order[t]-n
    teachers[t,i[idx]],teachers[t,j[idx]] = a[idx],1-a[idx]
    return teachers


def basis(teachers,center,k=16):
    z = teachers-center
    d,v = np.linalg.eigh(z.T@z/len(z))
    return np.sqrt(np.maximum(0,d[-k:]))[:,None]*v[:,-k:].T


def design(x,q):
    check(x.shape==(128,5) and q.shape[1]==5,'Visible measurements')
    a = np.vstack((x,q))
    r = 2*(rankdata(a,axis=0)-.5)/len(a)-1
    i,j = np.triu_indices(5)
    z = np.column_stack((r,a>0,r[:,i]*r[:,j]))
    z /= z.std(0).clip(.2)
    blocks = z[:128].reshape(4,32,-1)
    blocks -= blocks.mean(1,keepdims=True)
    return z[:128],z[128:]-z[128:].mean(0)


def residual(y,masked):
    check(y.shape==masked.shape==(128,6),'Paired examples')
    truth = ((rankdata(y.reshape(4,32,6),axis=1)-16.5)/31).reshape(128,6)
    return truth+.5-masked


def build(root,lock):
    directory = parent.parent.ROOT/'masked'
    cache = read(checked(directory/'issued.json',CACHE))
    check(cache['study']==973,'Masked references')
    out = root/'profiles'
    out.mkdir()
    files = {}
    for site,people in source.site_map().items():
        name = site+'.npz'
        with np.load(checked(directory/name,cache['files'][name])) as f:
            hidden,ids,ends = f['masked'][0],f['ids'],f['ends']
        r,q,e = [],[],[]
        for (person,pin),p,cells in zip(people.items(),hidden,np.split(ids,ends[:-1]),strict=True):
            with np.load(checked(prior.BANK/'inputs'/(person+'.npz'),pin)) as f:
                np.testing.assert_array_equal(cells,f['ids'])
                check(not np.intersect1d(cells,f['reference_ids']).size,'Duplicate cell')
                u,v = design(f['x'],f['query'])
                r.append(u)
                q.append(v)
                e.append(residual(f['y'],p))
        files[name] = save(out/name,people=list(people),ids=ids,ends=ends,r=r,q=np.vstack(q),e=e)
    return write(out/'issued.json',dict(study=1005,source=CACHE,lock=lock,files=files))


def solve(gram,rhs,shared,personal):
    """Eliminate each participant's deviation before solving the shared block."""
    eye = np.eye(gram.shape[-1])
    if not personal:
        common = np.linalg.solve(gram.sum(0)+shared*eye,rhs.sum(0)[...,None])[...,0]
        return np.broadcast_to(common,rhs.shape)
    inverse = np.linalg.inv(gram+personal*eye)
    separate = (inverse@rhs[...,None])[...,0]
    if not shared:
        return separate
    precision = shared*eye+personal*(inverse@gram).sum(0)
    common = np.linalg.solve(precision,personal*separate.sum(0)[...,None])
    return separate+personal*(inverse@common)[...,0]


def predict(rows):
    for mode in MODES:
        j = {'equal':1,'single':2}.get(mode,0)
        if mode=='center':
            yield [source.project(p) for p,*_ in rows]
            continue
        moments,targets = [],[]
        for p,f,h,d in rows:
            moments.append(h[j])
            targets.append(d[{'cycle':1,'no_offset':2}.get(mode,0)].T)
        h = np.stack(moments)
        ht = h.transpose(0,1,3,2)
        gram,rhs = ht@h,(ht@np.stack(targets)[...,None])[...,0]
        strength = {'weak':.1,'strong':10.}.get(mode,1.)
        w = solve(gram,rhs,0. if mode=='personal' else strength,
                  0. if mode=='shared' else (1. if mode=='personal' else 4*strength))
        yield [source.project(p+np.einsum('md,dnm->nm',a,f[j]))
               for (p,f,_,_),a in zip(rows,w,strict=True)]


def moments(bank,center,directions,r,q,e):
    raw = bank.reshape(310,-1)
    p = (center@raw).reshape(-1,6)
    f = (directions@raw).reshape(3,16,len(q),6)
    f -= f.mean(2,keepdims=True)
    shift = q.T@(p-bank[285])/len(q)
    cycle = np.roll(e.reshape(4,32,6),1,axis=1).reshape(128,6)
    d = r.T@e/128
    whitener = np.linalg.inv(np.linalg.cholesky(r.T@r/128+.2*np.eye(25)))*40
    discrepancy = whitener@np.stack([d-shift,r.T@cycle/128-shift,d])
    h = np.einsum('pn,adnm->ampd',whitener@q.T/len(q),f)
    return p,f,h,discrepancy


def issue(root,index,lock,profiles):
    note = read(checked(root/'profiles'/'issued.json',profiles))
    check(note['lock']==lock and note['source']==CACHE,'Profile manifest')
    sites = source.site_map()
    before = read(checked(START/'issued.json',CENTER))
    source_note = read(checked(START/'profiles/issued.json',before['profiles']))
    inherited = START/str(index)
    old = read(checked(inherited/'issued.json',before['pairs'][index]))
    archive,replay = source.old.recovered(index,old['replay'],sites)
    training,pair = replay['allowed'],replay['pair']
    check(pair==list(base.PAIRS[index])==old['pair'] and training==old['allowed'] and
          set(training)==set(sites)-set(pair) and old['source']==source.PINS[index],'Exclusion')
    for s in training:
        check(set(replay['inner'][s]['training'])==set(training)-{s},'Inner split')
    direct = np.r_[0:215,285]
    with np.load(checked(inherited/'fit.npz',old['files']['fit.npz'])) as f:
        center = f['weights'][0]
        grams = f['grams'][:,direct,:][:,:,direct]
    def directions_for(mode):
        teachers = winners(grams,mode)
        full = np.zeros((len(teachers),310))
        full[:,direct] = teachers
        return basis(full,center)
    directions = np.stack([directions_for(m) for m in ['joint','equal','single']])
    dest = root/str(index)
    dest.mkdir()
    files = {'fit.npz':save(dest/'fit.npz',center=center,directions=directions)}
    for site in pair:
        file = site+'.npz'
        with np.load(checked(root/'profiles'/file,note['files'][file])) as f:
            check(f['people'].tolist()==list(sites[site]),'Site order')
            qs = np.split(f['q'],f['ends'][:-1])
            ids = np.split(f['ids'],f['ends'][:-1])
            rs,es = f['r'],f['e']
        rows = []
        records = parent.records(START,site,sites[site],source_note,archive,replay)
        for (person,cells,bank),expected,r,q,e in zip(records,ids,rs,qs,es,strict=True):
            np.testing.assert_array_equal(cells,expected)
            rows.append(moments(bank,center,directions,r,q,e))
        forecasts = list(predict(rows))
        for person,cells,values in zip(sites[site],ids,zip(*forecasts,strict=True),strict=True):
            file = person+'.npz'
            with np.load(checked(inherited/file,old['files'][file])) as f:
                np.testing.assert_array_equal(cells,f['ids'])
                np.testing.assert_allclose(values[1],f['pred'][0],atol=2e-13,rtol=0.)
            np.testing.assert_allclose(np.mean(values,axis=1),.5,atol=2e-12,rtol=0.)
            files[file] = save(dest/file,ids=cells,pred=np.stack(values))
        print('Issued',site,flush=True)
    check(program(root)==lock,'Source changed')
    return write(dest/'issued.json',dict(study=1005,names=NAMES,lock=lock,pair=pair,allowed=training,
                 source=source.PINS[index],replay=old['replay'],profiles=profiles,parent=before['pairs'][index],
                 files=files))


if __name__=='__main__':
    dest = Path(sys.argv[1])
    lock = program(dest)
    print(build(dest,lock) if sys.argv[2]=='profiles' else issue(dest,int(sys.argv[2]),lock,sys.argv[3]))
