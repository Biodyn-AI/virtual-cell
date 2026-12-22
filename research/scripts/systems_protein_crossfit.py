"""973. Measure errors directly on masked paired cells, then transfer them locally."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
import torch

from scripts import systems_protein_twins as twin
from scripts import systems_protein_transplant as previous
from scripts.five_expected_rank_run import checked,check,read,write,digest

source,prior,base = previous.source,previous.prior,previous.base
PLAN = '0035824f77bdc0db3f1d61eb907e0fc6894984d1fc569ba20d26fcb9ea0dafd2'
NETWORK = '3b8bdda38d34800215648a2671795beab5d06654f0a80ba12aab704804431225'
VARIANTS = ('shift','natural','permuted')
MODES = (*VARIANTS,'displaced','no_residual','visible','no_peer','no_self','mean','no_direct')
NAMES = ['crossfit973']+['crossfit973/'+k for k in MODES[1:]]
REQUIRED = ['full','previous','adaptive_joint',NAMES[4],NAMES[3],NAMES[1],NAMES[2]]


def program(root):
    check(__debug__,'Enable checks')
    checked(prior.REPO/'docs/systems_protein_crossfit_plan.md',PLAN)
    return twin.program(root)


def save(path,**arrays):
    with path.open('xb') as f:
        np.savez(f,**arrays)
    return digest(path)


@torch.no_grad()
def hidden(z,y,models):
    """Hide the same reference block across all participants, including peer fits."""
    check(z.shape==(len(y),128,25) and y.shape[1:]==(128,6),'Reference alignment')
    held = []
    order = np.arange(128)
    for block in np.split(order,4):
        train = np.setdiff1d(order,block)
        features = z[:,np.r_[train,block]]
        held.append(np.mean([net(features,y[:,train])[0].numpy() for net in models],0,dtype=float))
    return np.concatenate(held,axis=1)


def errors(y,p,displaced=False):
    """Self comparisons contribute zero to the centered midrank numerator."""
    blocks = y.reshape(-1,32,6)
    residual = ((rankdata(blocks,axis=1)-16.5)/31).reshape(y.shape)-(p-.5)
    if displaced:
        residual = np.roll(residual.reshape(-1,32,6),1,axis=1).reshape(y.shape)
    return residual


def basis(x,p,visible=False):
    # x holds twice the centered pooled visible midranks. Query rows form one group.
    coords = x if visible else np.concatenate((x,3*(p-.5)),axis=-1)
    i,j = np.triu_indices(coords.shape[-1])
    terms = np.concatenate((coords,coords[...,i]*coords[...,j]),axis=-1)
    block = terms.reshape(-1,32,terms.shape[-1]) if x.ndim==3 else terms
    block -= block.mean(-2,keepdims=True)
    return terms


def regress(b,e):
    check(b.shape[:2]==e.shape[:2] and len(b)>1,'Peers required')
    left = b.transpose(0,2,1)
    gram,rhs = left@b,left@e
    eye = np.eye(b.shape[-1])
    own = np.linalg.solve(gram+32*eye,rhs)
    # Summing the others' products is equivalent to stacking their centered rows.
    others = np.linalg.solve(gram.sum(0)-gram+12*(len(b)-1)*eye,rhs.sum(0)-rhs)
    return np.stack((own,others))


def corrections(z,y,held,direct,ends):
    visible = z[:,:,:5].numpy().astype(float)*(2./3)
    extra = []
    widths = np.diff(np.r_[0,ends])
    for j,k in enumerate((0,1,2,0,0)):
        b = basis(visible[:,:128],held[k],j==4)
        fits = regress(b,errors(y,held[k],j==3))
        queries = np.split(direct[k],ends[:-1])
        values = [basis(visible[i,128:128+n],p,j==4)@fits[:,i]
                  for i,(p,n) in enumerate(zip(queries,widths,strict=True))]
        extra.append(np.concatenate(values,axis=1))
    return np.stack(extra)


def build(root,lock):
    """No query answers. Only the site indices and 128 paired examples enter this stage."""
    note = read(checked(previous.NETWORK/'issued.json',NETWORK))
    check(note['study']==971 and note['names']==previous.RAW and note['training']==twin.sources.PIN,
          'Wrong 971 issue')
    models = {k:[] for k in VARIANTS}
    for mode in VARIANTS:
        for seed in (5964,6964,7964):
            path = f'weights{seed}_{mode}.npz'
            net = twin.Twins()
            with np.load(checked(previous.NETWORK/path,note['files'][path])) as f:
                net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
            models[mode].append(net.eval())
    folder = root/'masked'
    folder.mkdir()
    files = {}
    for site,people in source.site_map().items():
        ids,z,ref,ends = twin.example(people)
        file = site+'.npz'
        with np.load(checked(previous.NETWORK/file,note['files'][file])) as f:
            np.testing.assert_array_equal(f['ids'],ids)
            np.testing.assert_array_equal(f['ends'],ends)
            np.testing.assert_array_equal(f['names'],previous.RAW)
            direct = f['pred'][[7,5,6]]
        masked = np.stack([hidden(z[:,:128],ref,models[k]) for k in VARIANTS])
        extra = corrections(z,ref.numpy(),masked,direct,ends)
        check(extra.shape==(5,2,len(ids),6) and np.isfinite(extra).all(),'Invalid residuals')
        files[file] = save(folder/file,ids=ids,ends=ends,masked=masked,direct=direct,extra=extra)
        print(site,len(ids),flush=True)
    return write(folder/'issued.json',dict(study=973,lock=lock,source=NETWORK,files=files))


def design(bank,direct,extra):
    anchor = bank[source.ANCHOR].mean(0)-.5
    blocks = []
    for k,e in zip((0,1,2,0,0),extra,strict=True):
        network = direct[k]-.5
        for signed in e:
            blocks.extend([signed,signed*(2*anchor),signed*(2*network),signed*(4*(network-anchor))])
    residuals = np.stack(blocks)
    residuals -= residuals.mean(1,keepdims=True)
    return np.concatenate([bank,direct,residuals])


def products(x,y):
    # The 70 inherited and 40 new residual terms are signed, not direct predictions.
    errors = x.reshape(len(x),-1).copy()
    errors[:215] -= y.ravel()
    errors[285:288] -= y.ravel()
    return errors@errors.T/y.size


def selections():
    for k,mode in enumerate(MODES):
        direct = list(range(215))
        if mode!='no_direct':
            direct.append(285+(k if k<3 else 0))
        start = 288+8*dict(natural=1,permuted=2,displaced=3,visible=4).get(mode,0)
        extra = np.arange(start,start+8)
        if mode=='no_residual':
            extra = extra[:0]
        if mode=='no_peer':
            extra = extra[:4]
        if mode=='no_self':
            extra = extra[4:]
        yield mode,np.r_[direct,215:285,extra],len(direct)


def records(root,site,roster,note,folder,replay):
    file = site+'.npz'
    with np.load(checked(root/'masked'/file,note['files'][file])) as f:
        parts = np.split(f['ids'],f['ends'][:-1])
        direct = np.split(f['direct'],f['ends'][:-1],axis=1)
        extra = np.split(f['extra'],f['ends'][:-1],axis=2)
    for key,ids,p,e in zip(roster,parts,direct,extra,strict=True):
        name = key+'.npz'
        with np.load(checked(folder/name,replay['files'][name])) as f:
            np.testing.assert_array_equal(f['ids'],ids)
            yield key,ids,design(f['bank'],p,e)


def issue(root,index,lock,masked):
    sites = source.site_map()
    note = read(checked(root/'masked'/'issued.json',masked))
    check(note['lock']==lock and note['source']==NETWORK,'Unrecognized residuals')
    past = source.old.ROOT/str(index)
    archive = read(checked(past/'issued.json',source.PINS[index]))
    folder,replay = source.old.recovered(index,archive['replay'],sites)
    training,pair = replay['allowed'],replay['pair']
    check(pair==list(base.PAIRS[index]) and set(training)==set(sites)-set(pair),'Exclusion')
    for s in training:
        check(set(replay['inner'][s]['training'])==set(training)-{s},'Inner split')
    with np.load(checked(past/'fit.npz',archive['files']['fit.npz'])) as f:
        expected = f['products'][:,:285,:285]
        denom = f['denominators']
        np.testing.assert_array_equal(denom,replay['denom'])
    reader = base.reader()
    grams = []
    for j,site in enumerate(training):
        total = np.zeros((328,328))
        for key,_,x in records(root,site,sites[site],note,folder,replay):
            total += products(x,base.targets(reader,training,site,key))
        total /= len(sites[site])
        np.testing.assert_allclose(total[:285,:285],expected[j],rtol=0.,atol=2.e-14)
        grams.append(total)
        print('Training',site,flush=True)
    grams = np.asarray(grams)
    q = grams/denom[:,None,None]
    weights = np.zeros((len(MODES),328))
    proofs = {}
    for i,(mode,ids,n) in enumerate(selections()):
        weights[i,ids],proofs[mode] = source.adapt.profile(q[:,ids,:][:,:,ids],n,mode!='mean')
    dest = root/str(index)
    dest.mkdir()
    files = {'fit.npz':save(dest/'fit.npz',weights=weights,grams=grams,denom=denom)}
    for site in pair:
        for key,ids,x in records(root,site,sites[site],note,folder,replay):
            raw = (weights@x.reshape(len(x),-1)).reshape(len(MODES),len(ids),6)
            forecast = np.stack([source.project(v) for v in raw])
            check(np.isfinite(forecast).all() and len(forecast)==10,'Forecasts')
            np.testing.assert_allclose(forecast.mean(1),.5,rtol=0.,atol=2e-12)
            files[key+'.npz'] = save(dest/(key+'.npz'),ids=ids,pred=forecast)
        print('Issued',site,flush=True)
    check(program(root)==lock,'Source changed')
    return write(dest/'issued.json',dict(study=973,names=NAMES,lock=lock,pair=pair,allowed=training,
                 source=source.PINS[index],replay=archive['replay'],masked=masked,proofs=proofs,files=files))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dest = Path(sys.argv[1])
    lock = program(dest)
    print(build(dest,lock) if sys.argv[2]=='mask' else issue(dest,int(sys.argv[2]),lock,sys.argv[3]))
