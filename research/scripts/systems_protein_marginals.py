"""1020. Estimate signed mean and shape corrections from four training sites."""
from pathlib import Path
import sys
import numpy as np
from scripts import systems_protein_marginals_net as net
from scripts import systems_protein_orderflow as bank
from scripts.five_expected_rank_run import checked,check,read,write,digest

source,prior,base,save = bank.source,bank.prior,bank.base,bank.save
ROOT = prior.BASE/'2026-12-19-systems-protein-spectrum'
ISSUE = '7ca8127319f611ea444b5d2050ef6b80489637864b50eff9b22b53a30430d217'
AXIS = '048671feb07cd97c22bc42bcf8ea8ccef0c78365a561e6532a3de4469f5d2b09'
START = prior.BASE/'2026-12-19-systems-protein-orderflow'
CENTER = 'b46a21bab5acb0784e54f1aa074ff1c3460172889b4917fd2b4401fd0c4df148'
NETWORK = 'f3023c686b3c37bb3063c41ad9eee6eee41ec275dc55abdd753684d6b7844028'
NAMES = ['marginals1020',*['marginals1020/'+k for k in (*net.MODES[1:],'no_shape','axis')],
         *['marginals1020/direct_'+k for k in net.MODES]]
REQUIRED = ['full','previous','orderflow991','spectrum1013',*NAMES[1:6]]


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
    check(note['lock']==NETWORK and note['study']==1020 and note['plan']==net.PLAN and
          note['training']==net.twin.sources.PIN and note['names']==list(net.MODES),'Direct estimates')
    return note


def features(anchor,shift,axis,direct,knots):
    n = len(anchor)
    check(anchor.shape==shift.shape==axis.shape==(n,6) and direct.shape==(4,n,6)
          and knots.shape==(4,n,6,7),'Feature axes')
    x = np.zeros((6,35,n,6))
    estimates = np.concatenate([direct,direct[:1],axis[None]])
    x[:,0] = estimates-shift
    x[:,1] = estimates-anchor
    x[:4,2] = knots[...,3]-direct
    x[:4,3] = knots[...,5]+knots[...,1]-2*direct
    x[:4,4] = (direct-.5)*(knots[...,6]-knots[...,0]-.75)
    x[:,:5] -= x[:,:5].mean(2,keepdims=True)
    for k in range(6):
        x[:,5+5*k:10+5*k,:,k] = x[:,:5,:,k]
    return x


def cross(x,error):
    rows = np.concatenate([np.broadcast_to(error,(6,1,*error.shape)),x],axis=1)
    flat = rows.reshape(6,36,-1)
    grams = flat@flat.transpose(0,2,1)/error.size
    independent = np.zeros_like(grams)
    for k in range(6):
        marker = rows[:,:,:,k].copy()
        independent += marker@marker.transpose(0,2,1)/error.size
    return grams,independent


def solve(grams):
    check(grams.shape==(4,6,36,36) and np.all(grams[:,:,0,0]>0.),'Missing calibration')
    normalized = (grams/grams[:,:,:1,:1]).mean(0)
    return np.stack([np.linalg.solve(q[1:,1:]+.002*np.eye(35),-q[1:,0]) for q in normalized])


def issue(root,index,lock,profiles):
    note = profile(root,profiles)
    sites = source.site_map()
    before = read(checked(START/'issued.json',CENTER))
    archive_note = read(checked(START/'profiles/issued.json',before['profiles']))
    inherited = START/str(index)
    old = read(checked(inherited/'issued.json',before['pairs'][index]))
    archive,replay = source.old.recovered(index,old['replay'],sites)
    training,pair = replay['allowed'],replay['pair']
    check(pair==list(base.PAIRS[index])==old['pair'] and training==old['allowed'] and
          set(training)==set(sites)-set(pair) and old['source']==source.PINS[index],'Exclusion')
    for s in training:
        check(set(replay['inner'][s]['training'])==set(training)-{s},'Inner split')
    with np.load(checked(inherited/'fit.npz',old['files']['fit.npz'])) as f:
        anchor = f['weights'][0]
        expected = (f['grams']@anchor)@anchor
    axis = read(checked(ROOT/'profiles/issued.json',AXIS))
    check(axis['names'][1]=='axis','Axis forecast')

    def records(site):
        file = site+'.npz'
        with np.load(checked(root/'profiles'/file,note['files'][file])) as f:
            check(f['names'].tolist()==list(net.MODES),'Network ordering')
            ends,ids = f['ends'],f['ids']
            direct,knots = f['pred'].mean(0),f['knots']
        with np.load(checked(ROOT/'profiles'/file,axis['files'][file])) as f:
            np.testing.assert_array_equal(f['ids'],ids)
            np.testing.assert_array_equal(f['ends'],ends)
            earlier = f['pred'][:,1].mean(0)
        rows = bank.records(START,site,sites[site],archive_note,archive,replay)
        start = 0
        for (person,cells,old_x),stop in zip(rows,ends,strict=True):
            loc = slice(start,stop)
            start = stop
            np.testing.assert_array_equal(cells,ids[loc])
            baseline = (anchor@old_x.reshape(310,-1)).reshape(-1,6)
            x = features(baseline,old_x[285],earlier[loc],direct[:,loc],knots[:,loc])
            yield person,cells,baseline,x,direct[:,loc]

    reader = base.reader()
    grams = np.zeros((4,6,36,36))
    independent = np.zeros_like(grams)
    for j,site in enumerate(training):
        for person,_,baseline,x,_ in records(site):
            error = baseline-base.targets(reader,training,site,person)
            block,audit = cross(x,error)
            grams[j] += block/len(sites[site])
            independent[j] += audit/len(sites[site])
        np.testing.assert_allclose(grams[j,:,0,0],expected[j],atol=2.e-13,rtol=0.)
        print('Training',site,flush=True)
    np.testing.assert_allclose(grams,independent,atol=2.e-13,rtol=0.)
    weights = solve(grams)
    dest = root/str(index)
    dest.mkdir()
    files = {'fit.npz':save(dest/'fit.npz',weights=weights,grams=grams,independent=independent)}
    for site in pair:
        for person,cells,baseline,x,direct in records(site):
            file = person+'.npz'
            raw = baseline+np.einsum('ij,ijkl->ikl',weights,x)
            values = np.concatenate((np.stack([source.project(v) for v in raw]),direct))
            np.testing.assert_allclose(values.mean(1),.5,atol=2.e-12,rtol=0.)
            files[file] = save(dest/file,ids=cells,pred=values)
        print('Issued',site,flush=True)
    check(program(root)==lock,'Source changed')
    return write(dest/'issued.json',dict(study=1020,names=NAMES,lock=lock,pair=pair,allowed=training,
                 source=source.PINS[index],replay=old['replay'],profiles=profiles,parent=before['pairs'][index],
                 files=files,axis=AXIS))


if __name__=='__main__':
    dest = Path(sys.argv[1])
    print(issue(dest,int(sys.argv[2]),program(dest),sys.argv[3]))
