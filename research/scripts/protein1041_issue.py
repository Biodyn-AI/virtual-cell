"""1041. Freeze direct forecasts before calibrating on four sites at a time."""
from pathlib import Path
import sys
import numpy as np
import torch

from scripts import protein1041_net as net
from scripts import systems_protein_coalitions as bank
from scripts.five_expected_rank_run import checked,check,read,write,digest

NAMES = ['conditional1041',*['conditional1041/'+k for k in net.VARIANTS[1:]],
         *['conditional1041/direct_'+k for k in net.MODES]]
LOCK = '81230d3b11c0a58d2bbc544765f8fa69c3dfc283fa95126ed0499cb4e456b863'


def frozen(root,pin):
    check(net.locked(root)==LOCK and __debug__,'Model changed')
    for line in checked(root/'issue.sha256',pin).read_text().splitlines():
        h,name = line.split('  ',1)
        checked(root/'repo'/name,h)
        checked(net.prior.REPO/name,h)


def networks(root,pins):
    models = []
    for seed,pin in zip(net.SEEDS,pins,strict=True):
        note = read(checked(root/f'fit{seed}.json',pin))
        check(note['training']==net.twin.sources.PIN and note['steps']==net.STEPS and
              note['seed']==seed and note['lock']==LOCK and note['plan']==net.PLAN,'Weights')
        group = {}
        for mode in net.MODES:
            model = net.Network(mode).eval()
            name = f'weights{seed}_{mode}.npz'
            with np.load(checked(root/name,note['files'][name])) as f:
                check(np.isfinite(f['trace']).all() and f['trace'].shape==(net.STEPS,2),'Trace')
                np.testing.assert_array_equal(f['mask'],model.mask)
                model.load_state_dict({k:torch.from_numpy(f[k]) for k in model.state_dict()})
            group[mode] = model
        models.append(group)
    return models


@torch.no_grad()
def direct(models,z,y,ends):
    length = torch.from_numpy(np.diff(np.r_[0,ends]))
    full = models['joint']
    joint,start = full(z,y,length)
    forecasts = [joint,models['separate'](z,y,length)[0],models['unit'](z,y,length)[0],
                 start,full(z,y.roll(1,1),length)[0],full(z,y,length,'no_personal')[0],
                 full(z,y,length,'no_shared')[0]]
    return np.stack([np.vstack([net.twin.project(r[:n]) for r,n in zip(p.numpy(),length,strict=True)])
                     for p in forecasts])


def prepare(root,lock,pins):
    models = networks(root,pins)
    files = {}
    out = root/'profiles'
    out.mkdir()
    for site,people in bank.source.site_map().items():
        ids,z,y,ends = net.twin.example(people)
        pred = np.mean([direct(group,z,y,ends) for group in models],0)
        check(pred.shape==(7,len(ids),6) and np.isfinite(pred).all(),'Incomplete forecasts')
        name = site+'.npz'
        files[name] = bank.save(out/name,ids=ids,ends=ends,pred=pred)
        print(site,len(ids),flush=True)
    return write(out/'issued.json',dict(fits=pins,lock=lock,names=net.VARIANTS,files=files))


def features(anchor,shift,direct):
    x = np.stack([direct-anchor,direct-shift],axis=-1)
    x -= x.mean(1,keepdims=True)
    marked = x[:,:,:,None,:]*np.eye(6)[None,None,:,:,None]
    return np.concatenate([x,marked.reshape(*x.shape[:3],12)],axis=-1)


def moments(x,error):
    full = np.concatenate([np.broadcast_to(error[None,:,:,None],(*x.shape[:3],1)),x],axis=-1)
    flat = full.reshape(7,-1,15)
    return flat.transpose(0,2,1)@flat/error.size


def solve(grams):
    check(grams.shape==(4,7,15,15) and np.all(grams[:,:,0,0]>0.),'Missing calibration')
    matrices = (grams/grams[:,:,:1,:1]).mean(0)
    return np.stack([np.linalg.solve(q[1:,1:]+.002*np.eye(14),-q[1:,0]) for q in matrices])


def rows(root,profile,index):
    sites = bank.source.site_map()
    start = read(checked(bank.START/'issued.json',bank.CENTER))
    inherited = read(checked(bank.START/'profiles/issued.json',start['profiles']))
    origin = bank.START/str(index)
    old = read(checked(origin/'issued.json',start['pairs'][index]))
    folder,replay = bank.source.old.recovered(index,old['replay'],sites)
    training,pair = replay['allowed'],replay['pair']
    check(pair==list(bank.base.PAIRS[index])==old['pair'] and training==old['allowed']
          and set(training)==set(sites)-set(pair) and old['source']==bank.source.PINS[index],'Exclusion')
    for site in training:
        check(set(replay['inner'][site]['training'])==set(training)-{site},'Inner split')
    with np.load(checked(origin/'fit.npz',old['files']['fit.npz'])) as f:
        anchor = f['weights'][0]
        expected = (f['grams']@anchor)@anchor

    def records(site):
        filename = site+'.npz'
        with np.load(checked(root/'profiles'/filename,profile['files'][filename])) as p:
            direct,ids,ends = p['pred'],p['ids'],p['ends']
        check(len(ids)==ends[-1]==direct.shape[1],'Alignment')
        history = bank.bank.records(bank.START,site,sites[site],inherited,folder,replay)
        begin = 0
        for (person,cells,old_x),stop in zip(history,ends,strict=True):
            loc = slice(begin,stop)
            begin = stop
            np.testing.assert_array_equal(cells,ids[loc])
            baseline = (anchor@old_x.reshape(310,-1)).reshape(-1,6)
            yield person,cells,baseline,old_x[285],direct[:,loc]
    return pair,training,expected,records


def calibrate(root,lock,pin,index):
    profile = read(checked(root/'profiles/issued.json',pin))
    check(profile['lock']==lock and profile['names']==list(net.VARIANTS),'Profile history')
    pair,training,expected,records = rows(root,profile,index)
    sites = bank.source.site_map()
    reader = bank.base.reader()
    grams = np.zeros((4,7,15,15))
    for j,site in enumerate(training):
        for person,_,a,b,p in records(site):
            error = a-bank.base.targets(reader,training,site,person)
            grams[j] += moments(features(a,b,p),error)/len(sites[site])
        np.testing.assert_allclose(grams[j,:,0,0],expected[j],atol=2.e-13,rtol=0.)
        print('Training',site,flush=True)
    weights = solve(grams)
    path = root/str(index)
    path.mkdir()
    files = {'fit.npz':bank.save(path/'fit.npz',grams=grams,weights=weights)}
    for site in pair:
        blocks,keys = [],[]
        for _,cells,a,b,p in records(site):
            raw = a+np.einsum('md,mnkd->mnk',weights,features(a,b,p))
            pred = np.concatenate([np.stack([net.twin.project(v) for v in raw]),p[:3]])
            np.testing.assert_allclose(pred.mean(1),.5,atol=2.e-12,rtol=0.)
            blocks.append(pred)
            keys.append(cells)
        name = site+'.npz'
        files[name] = bank.save(path/name,ids=np.concatenate(keys),ends=np.cumsum(list(map(len,keys))),
                                pred=np.concatenate(blocks,1))
        print('Issued',site,flush=True)
    return write(path/'issued.json',dict(names=NAMES,allowed=training,pair=pair,files=files,
                 parent=bank.CENTER,profiles=pin,lock=lock))


def join(root,lock,pin,pairs):
    profile = read(checked(root/'profiles/issued.json',pin))
    sites = bank.source.site_map()
    check(len(sites)==6 and sum(map(len,sites.values()))==140,'Population')
    total = 0
    for i,(pair,sha) in enumerate(zip(bank.base.PAIRS,pairs,strict=True)):
        path = root/str(i)
        receipt = read(checked(path/'issued.json',sha))
        check(receipt['parent']==bank.CENTER and receipt['lock']==lock and receipt['profiles']==pin
              and receipt['names']==NAMES and receipt['pair']==list(pair)
              and set(receipt['allowed'])==set(sites)-set(pair),'Split')
        for site in pair:
            name = site+'.npz'
            with np.load(checked(path/name,receipt['files'][name])) as f, \
                 np.load(checked(root/'profiles'/name,profile['files'][name])) as p:
                for key in ('ids','ends'):
                    np.testing.assert_array_equal(f[key],p[key])
                check(f['pred'].shape==(10,len(f['ids']),6),'Completeness')
                total += len(f['ids'])
    check(total==107323,'Query count')
    return write(root/'issued.json',dict(study=1041,plan=net.PLAN,lock=lock,net=LOCK,pairs=pairs,
                 names=NAMES,profiles=pin,sites=list(sites),prior=net.prior.MANIFEST))


if __name__=='__main__':
    torch.set_num_threads(1)
    dest,lock,action,*args = sys.argv[1:]
    root = Path(dest)
    frozen(root,lock)
    if action=='prepare':
        sha = prepare(root,lock,args)
    elif action=='join':
        sha = join(root,lock,args[0],args[1:])
    else:
        sha = calibrate(root,lock,args[0],int(action))
    frozen(root,lock)
    print(sha,flush=True)
