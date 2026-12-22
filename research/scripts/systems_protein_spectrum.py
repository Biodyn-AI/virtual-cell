"""Calibrate each new joint distribution estimator on four strictly separate cohorts."""
from pathlib import Path
import sys
import numpy as np
from scripts import systems_protein_spectrum_net as net
from scripts import systems_protein_orderflow as bank
from scripts.five_expected_rank_run import checked,check,read,write,digest

source,prior,base,save = bank.source,bank.prior,bank.base,bank.save
ROOT = prior.BASE/'2026-12-19-systems-protein-distillation'
ISSUE = '3d26bacddf484c30cdae8d660592bd29375389f43bf094436c2583f55276f0ec'
START = prior.BASE/'2026-12-19-systems-protein-orderflow'
CENTER = 'b46a21bab5acb0784e54f1aa074ff1c3460172889b4917fd2b4401fd0c4df148'
NETWORK = 'e96547821e946b1c88254d0b753fb49e2804447a46bf1586bdffa45b157dea8d'
NAMES = ['spectrum1013',*['spectrum1013/'+k for k in net.DIRECT[1:]],
         *['spectrum1013/direct_'+k for k in net.DIRECT]]
REQUIRED = ['full','previous','orderflow991','distillation1005',*NAMES[1:5]]


def program(root):
    check(net.program(root)==NETWORK,'Network source')
    manifest = root/'calibration.sha256'
    for line in manifest.read_text().splitlines():
        pin,name = line.split('  ')
        checked(root/'repo'/name,pin)
        checked(prior.REPO/name,pin)
    return digest(manifest)


def profile(root,pin):
    note = read(checked(root/'profiles'/'issued.json',pin))
    check(note['lock']==NETWORK and note['study']==1013 and note['plan']==net.PLAN and
          note['training']==net.twin.sources.PIN and note['names']==list(net.DIRECT),'Direct estimates')
    return note


def cross(x,y):
    # Only the last five rows are new. Recompute the same block independently
    # by marker before releasing the feature bank from memory.
    check(x.shape==(315,*y.shape) and y.shape[1]==6,'Target axes')
    rows = x.reshape(315,-1).copy()
    rows[:215] -= y.ravel()
    rows[285] -= y.ravel()
    rows[310:] -= y.ravel()
    new = rows[-5:]@rows.T/y.size
    second = np.zeros_like(new)
    for j in range(6):
        separate = x[:,:,j].copy()
        separate[np.r_[0:215,285,310:315]] -= y[:,j]
        second += separate[-5:]@separate.T/y.size
    return new,second,np.einsum('ij,ij->i',rows[:310],rows[:310])/y.size


def selections():
    for k,mode in enumerate(net.DIRECT):
        yield mode,np.r_[0:215,285,310+k,215:285,286:298]


def issue(root,index,lock,profiles):
    note = profile(root,profiles)
    sites = source.site_map()
    before = read(checked(START/'issued.json',CENTER))
    features = read(checked(START/'profiles/issued.json',before['profiles']))
    inherited = START/str(index)
    old = read(checked(inherited/'issued.json',before['pairs'][index]))
    archive,replay = source.old.recovered(index,old['replay'],sites)
    training,pair = replay['allowed'],replay['pair']
    check(pair==list(base.PAIRS[index])==old['pair'] and training==old['allowed'] and
          set(training)==set(sites)-set(pair) and old['source']==source.PINS[index],'Exclusion')
    for s in training:
        check(set(replay['inner'][s]['training'])==set(training)-{s},'Inner split')
    grams = np.zeros((4,315,315))
    with np.load(checked(inherited/'fit.npz',old['files']['fit.npz'])) as f:
        grams[:,:310,:310] = f['grams']
        denom = f['denom']
        np.testing.assert_array_equal(denom,replay['denom'])

    def records(site):
        file = site+'.npz'
        with np.load(checked(root/'profiles'/file,note['files'][file])) as f:
            check(f['names'].tolist()==list(net.DIRECT),'Network ordering')
            ids = np.split(f['ids'],f['ends'][:-1])
            inputs = np.split(f['pred'].mean(0),f['ends'][:-1],axis=1)
        rows = bank.records(START,site,sites[site],features,archive,replay)
        for (person,cells,old_x),axis,direct in zip(rows,ids,inputs,strict=True):
            np.testing.assert_array_equal(cells,axis)
            yield person,cells,np.concatenate((old_x,direct))

    reader = base.reader()
    independent = np.zeros((4,5,315))
    for j,site in enumerate(training):
        diag = np.zeros(310)
        for person,_,x in records(site):
            block,audit,squares = cross(x,base.targets(reader,training,site,person))
            np.testing.assert_allclose(block,audit,atol=2.e-13,rtol=0.)
            grams[j,310:] += block/len(sites[site])
            independent[j] += audit/len(sites[site])
            diag += squares/len(sites[site])
        grams[j,:310,310:] = grams[j,310:,:310].T
        np.testing.assert_allclose(diag,grams[j].diagonal()[:310],atol=2.e-13,rtol=0.)
        print('Training',site,flush=True)
    weights = np.zeros((5,315))
    proofs = {}
    q = grams/denom[:,None,None]
    for k,(mode,ids) in enumerate(selections()):
        weights[k,ids],proofs[mode] = source.adapt.profile(q[:,ids,:][:,:,ids],217,True)
    dest = root/str(index)
    dest.mkdir()
    files = {'fit.npz':save(dest/'fit.npz',weights=weights,grams=grams,denom=denom,independent=independent)}
    for site in pair:
        for person,cells,x in records(site):
            file = person+'.npz'
            raw = (weights@x.reshape(315,-1)).reshape(5,len(cells),6)
            values = np.concatenate((np.stack([source.project(v) for v in raw]),x[-5:]))
            np.testing.assert_allclose(values.mean(1),.5,atol=2.e-12,rtol=0.)
            files[file] = save(dest/file,ids=cells,pred=values)
        print('Issued',site,flush=True)
    check(program(root)==lock,'Source changed')
    return write(dest/'issued.json',dict(study=1013,names=NAMES,lock=lock,pair=pair,allowed=training,
                 source=source.PINS[index],replay=old['replay'],profiles=profiles,parent=before['pairs'][index],
                 files=files,proofs=proofs))


if __name__=='__main__':
    dest = Path(sys.argv[1])
    print(issue(dest,int(sys.argv[2]),program(dest),sys.argv[3]))
