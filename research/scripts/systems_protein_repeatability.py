"""960. Fit one repeat-panel ingredient at a time without moving the earlier benchmark."""
import sys
import numpy as np
from scripts import systems_protein_repeatability_recovery as source
from scripts import systems_protein_adaptive_run as old
from scripts import systems_protein_rebuild_run as base
from scripts import five_expected_rank_run as prior
from scripts.five_expected_rank_run import checked,check,read,write,digest,pressure
from scripts.repeat_percentile_projection import project

ROOT=source.ROOT
TWINS=prior.BASE/'2026-12-19-systems-protein-twins'
TWIN_LOCK='d849ed31310651ccdb6a0d8e927a464bfa983a4ac6aa220518eedc50b2e9ff52'
TRAINING='7365bdab06031e7496b0be91942a06f2a8f397f1716ef2819047aec8bbcd8d82'
TWIN_PLAN='988ce26973ca2fba31795184add4b0cb0d97deac16a33b70c3eafd92e61643d7'
RAW=['twins959/'+k for k in ('5959','6959','7959','initial','displaced','single','shuffled','full')]
SWAPS=('full','single','shuffled','initial','displaced')
NAMES=['repeat960']+['repeat960/'+k for k in (*SWAPS[1:],'mean','signed')]+RAW
REPLAY='3744f161c06dd38a82189a364c0e2e2f2e7d7dceab698e6d0edbcd9e090593d3'


def authenticate(lock,pin):
    check(__debug__,'Enable checks')
    for line in checked(ROOT/'frozen.sha256',lock).read_text().splitlines():
        sha,path=line.split('  ',1)
        checked(ROOT/path,sha)
    for path,sha in read(ROOT/'program.json').items():
        checked(prior.REPO/path,sha)
    check(read(checked(ROOT/'recovery.json',REPLAY))==source.stamp(),'Recovery mismatch')
    note=read(checked(TWINS/'issued.json',pin))
    check(note['study']==959 and note['names']==RAW and note['test']==prior.SITES and
          note['plan']==TWIN_PLAN and all(s+'.npz' in note['files'] for s in prior.SITES),
          'Wrong study 959 forecasts')
    checked(TWINS/'program.sha256',TWIN_LOCK)
    check(note['training']==TRAINING and note['steps']==3200 and note['lock']==TWIN_LOCK,
          'Wrong 959 training')
    for seed,sha in zip((5959,6959,7959),note['fits'],strict=True):
        training=read(checked(TWINS/f'fit{seed}.json',sha))
        check(training['training']==TRAINING and training['seed']==seed and training['lock']==TWIN_LOCK
              and training['plan']==TWIN_PLAN and training['steps']==3200,'Wrong twin model')
        for mode in ('full','single','shuffled'):
            key=f'weights{seed}_{mode}.npz'
            check(note['files'][key]==training['files'][key],'Changed 959 weights')
            checked(TWINS/key,note['files'][key])
    return source.sources(),note


def recovered(index,pin,sites):
    folder=ROOT/('replay'+str(index))
    r=read(checked(folder/'issued.json',pin))
    parent=old.parent(index)
    check(r['study']==960 and r['plan']==source.PLAN and r['code']==REPLAY and
          r['pair']==parent['pair'] and r['index']==index and r['parent']==source.states.ISSUED[index]
          and r['allowed']==parent['allowed'] and r['inner']==parent['inner']
          and set(r['files'])=={k+'.npz' for roster in sites.values() for k in roster},
          'Unexpected training sources')
    return folder,r


def align(packet,axes):
    np.testing.assert_array_equal(packet['ends'],np.cumsum([len(x) for x in axes]))
    np.testing.assert_array_equal(packet['ids'],np.concatenate(axes))
    pred=packet['pred']
    check(packet['names'].tolist()==RAW and pred.shape==(8,len(packet['ids']),6)
          and pred.dtype==np.float64 and 0<=pred.min()<=pred.max()<=1,'Invalid raw forecast')
    parts=np.split(pred,packet['ends'][:-1],axis=1)
    for part in parts:
        check(np.max(abs(part.mean(1)-.5))<2.e-12,'Invalid participant mean')
    return parts


def participants(site,people,folder,r,note):
    axes=[]
    for key,pin in people.items():
        with np.load(checked(prior.BANK/'inputs'/(key+'.npz'),pin)) as f:
            axes.append(f['ids'])
    filename=site+'.npz'
    with np.load(checked(TWINS/filename,note['files'][filename])) as f:
        parts=align(f,axes)
    for key,ids,extra in zip(people,axes,parts,strict=True):
        name=key+'.npz'
        with np.load(checked(folder/name,r['files'][name])) as f:
            np.testing.assert_array_equal(ids,f['ids'])
            bank,before=f['bank'],f['pred']
        check(bank.shape==(285,len(ids),6),'Wrong 875 panel size')
        yield key,ids,bank,before,extra


def scalar_terms(earlier,extra,target):
    direction=extra-earlier
    return np.array([np.mean((target-earlier)*direction),np.mean(direction**2)])


def signed(terms,scale):
    cross,square=(np.asarray(terms)/np.asarray(scale)[:,None]).mean(0)
    return float(cross/(square+old.model.PENALTY))


def fit(products,scale):
    check(products.shape==(4,293,293) and len(scale)==4 and min(scale)>0,'Invalid training scale')
    g=products/np.asarray(scale)[:,None,None]
    weights=np.zeros((len(SWAPS),293))
    proofs={}
    for i,name in enumerate(SWAPS):
        selected=np.r_[0:215,285+RAW.index('twins959/'+name),215:285]
        weights[i,selected],proofs[name]=old.model.profile(g[:,selected,:][:,:,selected],216,True)
    return weights,proofs


def assemble(bank,extra,before,weights,alpha):
    joined=np.concatenate([bank,extra])
    raw=(weights@joined.reshape(293,-1)).reshape(len(SWAPS),*before.shape)
    projected=[project(m) for m in raw]
    projected.extend([.5*(before+extra[-1]),project(before+alpha*(extra[-1]-before))])
    return np.concatenate([projected,extra])


def issue(lock,pin,index,replay):
    sites,note=authenticate(lock,pin)
    folder,r=recovered(index,replay,sites)
    allowed=r['allowed']
    reader=base.reader()
    grams=[]
    terms=[]
    for site in allowed:
        total=scalar=0.
        for key,ids,bank,before,extra in participants(site,sites[site],folder,r,note):
            y=base.targets(reader,allowed,site,key)
            direct=np.concatenate([bank[:215],extra])
            ordered=np.r_[0:215,223:293,215:223]
            gram=old.model.moments(direct,bank[215:].transpose(1,2,0),y)
            total+=gram[np.ix_(ordered,ordered)]
            scalar+=scalar_terms(before,extra[-1],y)
        grams.append(total/len(sites[site]))
        terms.append(scalar/len(sites[site]))
        print('Training',site,pressure(),flush=True)
    grams=np.array(grams)
    denom=np.asarray(r['denom'])
    for j,g in enumerate(grams):
        check(abs(base.model.denominator(g[None,:215,:215])-denom[j])<2.e-14,'Changed denominator')
    weights,proofs=fit(grams,denom)
    alpha=signed(terms,denom)
    dest=ROOT/str(index)
    dest.mkdir()
    with (dest/'fit.npz').open('xb') as f:
        np.savez(f,weights=weights,products=grams,denominators=denom,terms=terms,alpha=alpha)
    files={'fit.npz':digest(dest/'fit.npz')}
    total=0
    prev_dir=old.ROOT/str(index)
    archive=read(checked(prev_dir/'issued.json',source.states.ISSUED[index]))
    for site in r['pair']:
        for key,ids,bank,before,extra in participants(site,sites[site],folder,r,note):
            file=key+'.npz'
            with np.load(checked(prev_dir/file,archive['files'][file])) as prior_fit:
                original=prior_fit['pred'][0]
            np.testing.assert_allclose(before,original,atol=2.e-13,rtol=0.)
            pred=assemble(bank,extra,original,weights,alpha)
            check(pred.shape==(len(NAMES),len(ids),6) and 0<=pred.min()<=pred.max()<=1 and
                  np.max(abs(pred.mean(1)-.5))<2.e-12,'Invalid calibrated midranks')
            name=key+'.npz'
            with (dest/name).open('xb') as f:
                np.savez(f,ids=ids,pred=pred)
            files[name]=digest(dest/name)
            total+=len(ids)
        print('Issued',site,pressure(),flush=True)
    return write(dest/'issued.json',dict(study=960,lock=lock,index=index,pair=r['pair'],allowed=allowed,
                 inner=r['inner'],replay=replay,twins=pin,methods=NAMES,files=files,cells=total,
                 proofs=proofs,weight=weights[:,285:].sum(1).tolist(),alpha=alpha))


if __name__=='__main__':
    lock,pin,index,replay=sys.argv[1:]
    print('Saved',issue(lock,pin,int(index),replay))
