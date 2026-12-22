"""Recover study 875 separately for each pair, before using any new forecast."""
import sys
import numpy as np
from scripts import systems_protein_states_run as states
from scripts import systems_protein_adaptive_run as old
from scripts import systems_protein_rebuild_run as base
from scripts import five_expected_rank_run as prior
from scripts.five_expected_rank_run import checked,check,read,write,digest,pressure

ROOT=prior.BASE/'2026-12-19-systems-protein-repeatability'
PROTO='docs/systems_protein_repeatability_plan.md'
PLAN='066a0c3c0e587f1f952410131192accd0a511acf999074614bb888d4afd7b38f'
CODE=('scripts/systems_protein_repeatability_recovery.py','tests/test_systems_protein_repeatability_recovery.py')
LOCK='d448a028281805aa13a612dfdf09f3a7564b127a43572b2ac000954f9e6e8e77'
LEDGER='f0cd8fd9757f467ac4956a065060990dcb71c6c2bfed2a95f95012da92605638'
PINS=('091e55bec36744f3baf53cb47a89c43d718b44b9a2d81ec05f4d1486beb1e0dd',
      '10a41dc1aa896c02897429aa0b2f87e5d4874350fbe947fd3879eae6f6ef6765',
      '5c158b8afe391f26e262feabc756582cd13ce2d8fb28f4afcb85c8045db6fb8a')
REPORT='2d79178db4eb9d5f787c4d4aa6fb0feec1547538c5d55c5b880bc3ee94261891'
VIEW='99721dbd043607dcb76a250c0924a874854d933f91154ade69714eabf5f565b4'


def sources():
    checked(states.ROOT/'SHA256SUMS',LEDGER)
    checked(prior.REPO/PROTO,PLAN)
    return states.sources(LOCK)


def stamp():
    return {path:digest(prior.REPO/path) for path in CODE}


def columns(keep,w):
    ids=np.r_[0:215,215+np.asarray(keep)]
    check(len(set(ids))==len(ids)==285 and not np.delete(w,ids).any(),'Unexpected adaptive terms')
    return ids


def compact(p,z,keep):
    return np.concatenate([p,z[:,:,keep].transpose(2,0,1)])


def baseline(bank,w):
    return old.model.predict(bank[:215],bank[215:].transpose(1,2,0),w[None])[0]


def moments(bank,y):
    return old.model.moments(bank[:215],bank[215:].transpose(1,2,0),y)


def recover(index,pin):
    checked(ROOT/'recovery.json',pin)
    check(read(ROOT/'recovery.json')==stamp() and __debug__,'Recovery script changed')
    sites=sources()
    r=old.parent(index)
    pair,allowed=base.PAIRS[index],r['allowed']
    previous=old.ROOT/str(index)
    matched=read(checked(previous/'issued.json',states.ISSUED[index]))
    check(matched['study']==875 and matched['lock']==states.PARENT and
          matched['parent']==old.ISSUED[index] and matched['inner']==r['inner'] and
          matched['allowed']==allowed and matched['pair']==list(pair),'Prior exclusion changed')
    keep=matched['groups']['adaptive_joint']
    with np.load(checked(previous/'fit.npz',matched['files']['fit.npz'])) as f:
        ids=columns(keep,f['weights'][0])
        weights=f['weights'][0,ids]
        products=f['products'][:,ids,:][:,:,ids]
        denom=f['denominators']
    for i,g in enumerate(products):
        check(abs(base.model.denominator(g[None,:215,:215])-denom[i])<1.e-14,'Denominator drift')
    # Preserve the exact fit routine's column order and memory layout.
    with np.load(checked(previous/'fit.npz',matched['files']['fit.npz'])) as f:
        refit,proof=old.model.profile((f['products']/denom[:,None,None])[:,ids,:][:,:,ids],215,True)
    np.testing.assert_array_equal(refit,weights)
    original=base.original()
    names=base.model.roster(original)
    check(names==r['methods'][:215],'Roster drift')
    packets=(read(checked(prior.ROOT/'direct.json',base.old.recent.OLD_DIRECT))['sites'],
             read(checked(base.old.recent.ROOT/'direct.json',base.MOVES))['sites'])
    replay=read(checked(base.old.ROOT/'replay.json',base.HISTORY))
    banks=[prior.release(k,'frozen') for k in prior.RANKS[:9]]
    reader=base.reader()
    folder=ROOT/('replay'+str(index))
    folder.mkdir()
    files={}
    gap=0.
    replay_gap=0.
    for site in [*allowed,*pair]:
        train=site in allowed
        iterator=(old.inner(index,r,site,sites[site],original,packets,banks,replay) if train
                  else old.received(index,r,site,sites[site]))
        total=0.
        for key,axis,p,z,groups in old.features(iterator,sites[site],names):
            check(groups==matched['groups'],'Misaligned feature layout')
            bank=compact(p,z,keep)
            pred=baseline(bank,weights)
            name=key+'.npz'
            check(name not in files,'Person collision')
            if train:
                total+=moments(bank,base.targets(reader,allowed,site,key))
            else:
                with np.load(checked(previous/name,matched['files'][name])) as f:
                    np.testing.assert_equal(f['ids'],axis)
                    gap=max(gap,float(abs(f['pred'][0]-pred).max()))
            with (folder/name).open('xb') as f:
                np.savez(f,bank=bank,ids=axis,pred=pred)
            files[name]=digest(folder/name)
        if train:
            replay_gap=max(replay_gap,float(abs(total/len(sites[site])-products[allowed.index(site)]).max()))
        check(gap<2.e-13 and replay_gap<2.e-14,'875 replay discrepancy')
        print(site,train,gap,replay_gap,pressure(),flush=True)
    return write(folder/'issued.json',dict(study=960,plan=PLAN,code=pin,index=index,pair=pair,
                 allowed=allowed,inner=r['inner'],parent=states.ISSUED[index],files=files,
                 prediction_gap=gap,product_gap=replay_gap,proof=proof,denom=denom.tolist(),weights=weights.tolist()))


if __name__=='__main__':
    print('Saved',recover(int(sys.argv[1]),sys.argv[2]))
