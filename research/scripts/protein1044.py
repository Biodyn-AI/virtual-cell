"""1044. Transport protein count scales without changing the rank task."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata
import torch

from scripts import protein1041_issue as issue
from scripts.five_expected_rank_run import checked,check,read,write

PLAN = 'edd09bee4bccb528c6afb423450335c723a01b04cb1cac33c4649a49c3e94491'
HISTORY = '4aeabf1e42d84e3ff84eb2a2cee96bc58277fed8e4123b9f474a480ab811301d'
PARENT = issue.net.prior.BASE/'2026-12-21-protein-1041'
NAMES = ['transport1044']+['transport1044/'+key for key in
        ('identity','uniform','median','visible','paired','reverse','direct','direct_median','direct_uniform')]


def frozen(root,lock):
    checked(Path('docs/protein1044_plan.md'),PLAN)
    receipt = read(checked(PARENT/'issued.json',HISTORY))
    issue.frozen(PARENT,receipt['lock'])
    for line in checked(root/'model.sha256',lock).read_text().splitlines():
        h,name = line.split('  ',1)
        checked(root/'repo'/name,h)
        checked(issue.net.prior.REPO/name,h)
    return receipt


def factors(ref,templates):
    check(templates.shape==(9,11) and ref.shape[-1]==11,'Marker templates')
    centers = np.vstack([templates,np.median(templates,0)])
    multiplier = np.clip(centers/np.maximum(.01,ref.mean((0,1))),1/128,128)
    med = multiplier[-1]
    return np.vstack([np.ones(11),multiplier,np.r_[med[:5],np.ones(6)],np.r_[np.ones(5),med[5:]]])


def scaled(counts,w):
    out = (counts*w).astype(np.float32)
    # Strictly increasing on all observed count values preserves every tied rank.
    for j,k in enumerate(w):
        values = np.unique(counts[...,j])
        transformed = (values.astype(float)*k).astype(np.float32)
        check(np.all(np.diff(transformed)>0) and np.array_equal(values==0,transformed==0),'Rank changed')
    return torch.from_numpy(out)


@torch.no_grad()
def predict(nets,ref,queries,w):
    paired = scaled(ref,w)
    z = []
    for cells,q in zip(paired,queries,strict=True):
        x = torch.cat([cells[:,:5],scaled(q,w[:5])],0)
        z.append(issue.net.twin.features(x[None])[0])
    inputs = torch.nn.utils.rnn.pad_sequence(z,batch_first=True)
    lengths = torch.tensor(list(map(len,queries)))
    seeds = []
    for model in nets:
        raw = model(inputs,paired[:,:,5:],lengths)[0].numpy()
        seeds.append(np.vstack([issue.net.twin.project(r[:n]) for r,n in zip(raw,lengths,strict=True)]))
    return np.mean(seeds,0)


def masked(nets,ref,templates,index):
    held = np.arange(128)//32==index
    kept = ref[:,~held]
    visible = ref[:,held,:5]
    return np.stack([predict(nets,kept,visible,w).reshape(len(ref),32,6)
                     for w in factors(kept,templates)[:10]])


def weights(loss):
    check(loss.shape[:2]==(4,10) and loss.shape[-1]==6 and np.isfinite(loss).all(),'Masked scores')
    return softmax(-loss.mean((0,2))/.0005,axis=0)


def combine(p,w):
    direct = np.einsum('mc,mnc->nc',w,p[:10])
    reverse = np.einsum('mc,mnc->nc',np.vstack([w[0],w[:0:-1]]),p[:10])
    return np.stack([direct,p[0],p[1:10].mean(0),p[10],p[11],p[12],reverse])


def templates():
    src = issue.net.twin.sources
    with np.load(checked(src.BANK,src.PIN)) as bank:
        x,y,s = bank['x'],bank['y'],bank['source']
    labs = np.unique(s)
    values = np.stack([np.r_[x[s==lab].mean((0,1)),y[s==lab].mean((0,1))] for lab in labs])
    return labs,values


def inputs(people):
    cells,visible,ids = [],[],[]
    for person,pin in people.items():
        path = issue.net.prior.BANK/'inputs'/(person+'.npz')
        with np.load(checked(path,pin)) as f:
            check(not np.intersect1d(f['ids'],f['reference_ids']).size,'Reused example')
            cells.append(np.column_stack([f['x'],f['y']]))
            visible.append(f['query'])
            ids.append(f['ids'])
    return np.stack(cells),visible,np.concatenate(ids)


def prepare(root,lock,receipt):
    older = read(checked(PARENT/'profiles/issued.json',receipt['profiles']))
    groups = issue.networks(PARENT,older['fits'])
    nets = [g['joint'] for g in groups]
    labs,means = templates()
    files = {}
    out = root/'profiles'
    out.mkdir()
    for site,people in issue.bank.source.site_map().items():
        name = site+'.npz'
        ref,queries,ids = inputs(people)
        loss = []
        for j in range(4):
            q = masked(nets,ref,means,j)
            target = (rankdata(ref[:,32*j:32*(j+1),5:],axis=1)-.5)/32
            loss.append(np.mean((q-target)**2,axis=2))
        loss = np.stack(loss)
        w = weights(loss)
        scales = factors(ref,means)
        maps = np.stack([predict(nets,ref,queries,f) for f in scales])
        direct = combine(maps,w)
        ends = np.cumsum(list(map(len,queries)))
        with np.load(checked(PARENT/'profiles'/name,older['files'][name])) as f:
            np.testing.assert_array_equal(ids,f['ids'])
            np.testing.assert_array_equal(ends,f['ends'])
            np.testing.assert_allclose(direct[1],f['pred'][0],rtol=0.,atol=2.e-12)
        files[name] = issue.bank.save(out/name,ids=ids,ends=ends,pred=direct,loss=loss,
                                      weights=w,scales=scales,maps=maps)
        print(site,len(ids),w[0].mean(),flush=True)
    return write(out/'issued.json',dict(plan=PLAN,lock=lock,parent=HISTORY,sources=labs.tolist(),
                 means=means.tolist(),files=files))


def calibrate(root,lock,pin,index,receipt):
    profiles = read(checked(root/'profiles/issued.json',pin))
    check(profiles['plan']==PLAN and profiles['parent']==HISTORY and profiles['lock']==lock,'Issue')
    pair,allowed,expected,rows = issue.rows(root,profiles,index)
    sites = issue.bank.source.site_map()
    reader = issue.bank.base.reader()
    folder = root/str(index)
    folder.mkdir()
    grams = np.zeros((4,7,15,15))
    files = {}
    for j,site in enumerate([*allowed,*pair]):
        name = site+'.npz'
        # Record the exact fold-specific anchor and direct covariate for review.
        cells,a,b,p = [],[],[],[]
        for person,ids,anchor,shift,components in rows(site):
            if site in allowed:
                err = anchor-issue.bank.base.targets(reader,allowed,site,person)
                grams[j] += issue.moments(issue.features(anchor,shift,components),err)/len(sites[site])
            cells.append(ids)
            a.append(anchor)
            b.append(shift)
            p.append(components)
        values = dict(ids=np.concatenate(cells),ends=np.cumsum(list(map(len,cells))),
                      anchor=np.vstack(a),shift=np.vstack(b))
        if site in allowed:
            np.testing.assert_allclose(grams[j,:,0,0],expected[j],atol=2.e-13,rtol=0.)
            if j==3:
                slopes = issue.solve(grams)
                files['fit.npz'] = issue.bank.save(folder/'fit.npz',weights=slopes,grams=grams)
        else:
            blocks = []
            for start,s,raw in zip(a,b,p,strict=True):
                out = start+np.einsum('md,mnkd->mnk',slopes,issue.features(start,s,raw))
                blocks.append(np.stack([*[issue.net.twin.project(v) for v in out],*raw[[0,3,2]]]))
            values['pred'] = np.concatenate(blocks,1)
            old = read(checked(PARENT/str(index)/'issued.json',receipt['pairs'][index]))
            with np.load(checked(PARENT/str(index)/name,old['files'][name])) as f:
                np.testing.assert_array_equal(f['ids'],values['ids'])
                np.testing.assert_allclose(f['pred'][0],values['pred'][1],rtol=0.,atol=2.e-12)
        files[name] = issue.bank.save(folder/name,**values)
        print(index,site,'training' if site in allowed else 'issued',flush=True)
    return write(folder/'issued.json',dict(study=1044,pair=pair,allowed=allowed,parent=HISTORY,
                 files=files,lock=lock,names=NAMES,profiles=pin))


def run(root,lock):
    torch.set_num_threads(1)
    receipt = frozen(root,lock)
    pin = prepare(root,lock,receipt)
    print('Profiles',pin,flush=True)
    pairs = [calibrate(root,lock,pin,i,receipt) for i in range(3)]
    frozen(root,lock)
    return write(root/'issued.json',dict(study=1044,parent=HISTORY,plan=PLAN,lock=lock,
                 profiles=pin,pairs=pairs,names=NAMES,sites=receipt['sites']))


if __name__=='__main__':
    print(run(Path(sys.argv[1]),sys.argv[2]))
