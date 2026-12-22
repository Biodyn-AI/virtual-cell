"""1044. Replay scale and fold selection with dense conditional equations."""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
import torch

from scripts import protein1044 as m
from scripts import protein1041_replay as audit
from scripts.five_expected_rank_run import checked,read,write

LOCK = 'ff09b8fc41038f07c3adb1c96c142293902280c8946ea0944532ca6747ba744f'


def scales(x,means):
    reference = x.reshape(-1,11).astype(float).mean(0).clip(.01)
    multipliers = np.ones((13,11))
    multipliers[1:10] = means/reference
    multipliers[10] = np.sort(means,axis=0)[4]/reference
    multipliers[11,:5] = multipliers[10,:5]
    multipliers[12,5:] = multipliers[10,5:]
    return np.maximum(1/128,np.minimum(128,multipliers))


@torch.no_grad()
def forecast(nets,ref,queries,w):
    n = ref.shape[1]
    y = torch.tensor(ref[:,:,5:]*w[5:],dtype=torch.float32)
    visible = [torch.tensor(np.vstack([r[:,:5],q])*w[:5],dtype=torch.float32)
               for r,q in zip(ref,queries,strict=True)]
    features = [m.issue.net.twin.features(x[None])[0] for x in visible]
    padded = torch.nn.utils.rnn.pad_sequence(features,batch_first=True)
    by_model = []
    for model in nets:
        # Keep the trained neural representation. Replace its elimination and
        # back-substitution by one dense solve over everyone at this site.
        start,errors,design,noise = model.parts(padded,y)
        design = design.numpy()
        coefficients = audit.conditional(design[:,:n].astype(float),noise.numpy().astype(float),
                                         errors.numpy().astype(float),36)
        values = start[:,n:].numpy()+np.einsum('bnkd,bd->bnk',design[:,n:],coefficients)
        by_model.append(np.vstack([m.issue.net.twin.project(r[:len(q)])
                                   for r,q in zip(values,queries,strict=True)]))
    return np.mean(by_model,0)


def combine(losses,maps):
    errors = losses.mean(0).mean(1)
    weights = np.exp((errors.min(0)-errors)/.0005)
    weights /= weights.sum(0)
    chosen,reverse = [],[]
    for k in range(6):
        chosen.append(weights[:,k]@maps[:10,:,k])
        reverse.append(weights[:,k]@maps[[0,*range(9,0,-1)],:,k])
    return weights,np.stack([np.stack(chosen,1),maps[0],sum(maps[1:10])/9,*maps[10:13],np.stack(reverse,1)])


def check_site(root,site,roster,nets,means,profiles):
    name = site+'.npz'
    refs,queries,ids = m.inputs(roster)
    loss = []
    for j in range(4):
        k = np.arange(32*j,32*j+32)
        train = np.delete(refs,k,axis=1)
        test = refs[:,k]
        y = (rankdata(test[:,:,5:],axis=1)-.5)/32
        estimates = np.stack([forecast(nets,train,test[:,:,:5],w).reshape(y.shape)
                              for w in scales(train,means)[:10]])
        loss.append(np.mean((estimates-y)**2,axis=2))
    basis = scales(refs,means)
    maps = np.stack([forecast(nets,refs,queries,w) for w in basis])
    w,combined = combine(np.stack(loss),maps)
    with np.load(checked(root/'profiles'/name,profiles['files'][name])) as f:
        np.testing.assert_array_equal(f['ids'],ids)
        np.testing.assert_array_equal(f['ends'],np.cumsum(list(map(len,queries))))
        np.testing.assert_allclose(f['scales'],basis,rtol=0.,atol=1.e-12)
        # Reconstruct the stored weights exactly from the saved masked losses as
        # well as through the separate, double-precision conditional solve.
        raw,exact = combine(f['loss'],f['maps'])
        np.testing.assert_allclose(raw,f['weights'],atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(exact,f['pred'],atol=1.e-12,rtol=0.)
        gaps = {key:float(np.max(abs(f[key]-x))) for key,x in
                [('loss',loss),('maps',maps),('weights',w),('pred',combined)]}
    assert gaps['loss']<1.e-6 and gaps['maps']<3.e-6 and gaps['weights']<1.e-4 and gaps['pred']<2.e-5,gaps
    return gaps


def verify(root,pin):
    if not __debug__:
        raise RuntimeError('Assertions required')
    parent = m.frozen(root,LOCK)
    issued = read(checked(root/'issued.json',pin))
    assert issued['plan']==m.PLAN and issued['parent']==m.HISTORY and issued['lock']==LOCK
    profiles = read(checked(root/'profiles/issued.json',issued['profiles']))
    receipt = read(checked(m.PARENT/'profiles/issued.json',parent['profiles']))
    nets = [group['joint'] for group in m.issue.networks(m.PARENT,receipt['fits'])]
    src = m.issue.net.twin.sources
    with np.load(checked(src.BANK,src.PIN)) as history:
        labels = history['source']
        xy = np.concatenate([history['x'],history['y']],axis=-1)
    assert profiles['sources']==np.unique(labels).tolist()
    means = np.stack([xy[labels==s].reshape(-1,11).mean(0) for s in profiles['sources']])
    np.testing.assert_allclose(means,profiles['means'],atol=1.e-12,rtol=0.)
    sites = m.issue.bank.source.site_map()
    reports = {}
    for site,people in sites.items():
        reports[site] = check_site(root,site,people,nets,means,profiles)
        print(site,reports[site],flush=True)

    reader = m.issue.bank.base.reader()
    for i,sha in enumerate(issued['pairs']):
        folder = root/str(i)
        proof = read(checked(folder/'issued.json',sha))
        pair,allowed = proof['pair'],proof['allowed']
        assert pair==list(m.issue.bank.base.PAIRS[i]) and set(allowed)==set(sites)-set(pair)
        # Use the verified 991 fold features stored by the issuer. The check of
        # 1041's identity output ties the stored features to the earlier run.
        def blocks(site):
            file = site+'.npz'
            with np.load(checked(folder/file,proof['files'][file])) as f, \
                 np.load(checked(root/'profiles'/file,profiles['files'][file])) as p:
                np.testing.assert_array_equal(f['ids'],p['ids'])
                np.testing.assert_array_equal(f['ends'],p['ends'])
                a,b,pred = f['anchor'],f['shift'],p['pred']
                begin = 0
                for person,end in zip(sites[site],f['ends'],strict=True):
                    yield person,a[begin:end],b[begin:end],pred[:,begin:end]
                    begin = end
        groups = [[(a,b,p,a-m.issue.bank.base.targets(reader,allowed,site,key))
                   for key,a,b,p in blocks(site)] for site in allowed]
        weights = audit.refit(groups)
        with np.load(checked(folder/'fit.npz',proof['files']['fit.npz'])) as f:
            np.testing.assert_allclose(weights,f['weights'],atol=1.e-10,rtol=0.)
        for site in pair:
            file = site+'.npz'
            predictions = []
            for _,a,b,p in blocks(site):
                forecasts = [m.issue.net.twin.project(r) for r in audit.correction(a,b,p,weights)]
                predictions.append(np.stack([*forecasts,p[0],p[3],p[2]]))
            with np.load(checked(folder/file,proof['files'][file])) as f:
                gap = float(abs(f['pred']-np.concatenate(predictions,axis=1)).max())
            assert gap<1.e-11
            reports[site]['calibration'] = gap
    assert len(reports)==6 and all('calibration' in r for r in reports.values())
    print(write(root/'replay.json',dict(study=1044,issue=pin,sites=reports)),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    verify(Path(sys.argv[1]),sys.argv[2])
