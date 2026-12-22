"""1025. Learn signed corrections from independent four-site calibration samples."""
from pathlib import Path
import sys
import numpy as np
from scripts import systems_protein_recalibration_profiles as net
from scripts import systems_protein_orderflow as bank
from scripts.five_expected_rank_run import checked,check,read,write,digest

source,prior,base,save = bank.source,bank.prior,bank.base,bank.save
ROOT = net.ROOT
ISSUE = '9e146c2ae4c9d50500fcb1cd38bb7ce2dd78279870d24c029a872e7f487185e6'
START = prior.BASE/'2026-12-19-systems-protein-orderflow'
CENTER = 'b46a21bab5acb0784e54f1aa074ff1c3460172889b4917fd2b4401fd0c4df148'
NETWORK = '9d3f03bcff278c38c3dba1cfd834d5e302c3cfda55110e0b3ee8fdffb780f927'
VARIANTS = ('no_coverage','no_reliability','displaced','personal','peers','no_states','midpoint','point','shared')
NAMES = ['recalibration1025',*['recalibration1025/'+k for k in VARIANTS]]
REQUIRED = ['full','previous','orderflow991','marginals1020','marginals1020/no_shape',*NAMES[1:]]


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
    check(note['lock']==NETWORK and note['study']==1025 and note['plan']==net.PLAN and
          note['source']==net.PROFILES and note['masked']==net.old.CACHE and note['names']==list(net.MODES),'Direct estimates')
    return note


def features(anchor,shift,direct,extra):
    n = len(anchor)
    check(anchor.shape==shift.shape==direct.shape==(n,6) and extra.shape==(5,4,n,6),'Feature axes')
    x = np.zeros((10,42,n,6))
    x[:,0] = direct-shift
    x[:,1] = direct-anchor
    for i,mode in enumerate(('joint',*VARIANTS)):
        j = net.MODES.index(mode) if mode in net.MODES else 0
        x[i,2:6] = extra[j]
        omit = {'no_coverage':[2,4],'no_reliability':[3,5],'personal':[4,5],'peers':[2,3]}
        x[i,omit.get(mode,[])] = 0.
    x[:,:6] -= x[:,:6].mean(2,keepdims=True)
    for k in range(6):
        x[:-1,6+6*k:12+6*k,:,k] = x[:-1,:6,:,k]
    return x


def cross(x,error):
    rows = np.concatenate([np.broadcast_to(error,(10,1,*error.shape)),x],axis=1)
    flat = rows.reshape(10,43,-1)
    grams = flat@flat.transpose(0,2,1)/error.size
    independent = np.zeros_like(grams)
    for k in range(6):
        marker = rows[:,:,:,k].copy()
        independent += marker@marker.transpose(0,2,1)/error.size
    return grams,independent


def solve(grams):
    check(grams.shape==(4,10,43,43) and np.all(grams[:,:,0,0]>0.),'Missing calibration')
    normalized = (grams/grams[:,:,:1,:1]).mean(0)
    return np.stack([np.linalg.solve(q[1:,1:]+.002*np.eye(42),-q[1:,0]) for q in normalized])


def unpack(packet,names):
    ids,ends = packet['ids'],packet['ends']
    direct,extra = packet['direct'],packet['extra']
    check(names==list(net.MODES) and ends[-1]==len(ids) and direct.shape==(len(ids),6)
          and extra.shape==(5,4,len(ids),6),'Profile axes')
    return ends,ids,direct,extra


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

    def records(site):
        file = site+'.npz'
        with np.load(checked(root/'profiles'/file,note['files'][file])) as f:
            ends,ids,direct,extra = unpack(f,note['names'])
        rows = bank.records(START,site,sites[site],archive_note,archive,replay)
        start = 0
        for (person,cells,old_x),stop in zip(rows,ends,strict=True):
            loc = slice(start,stop)
            start = stop
            np.testing.assert_array_equal(cells,ids[loc])
            baseline = (anchor@old_x.reshape(310,-1)).reshape(-1,6)
            x = features(baseline,old_x[285],direct[loc],extra[:,:,loc])
            yield person,cells,baseline,x

    reader = base.reader()
    grams = np.zeros((4,10,43,43))
    independent = np.zeros_like(grams)
    for j,site in enumerate(training):
        for person,_,baseline,x in records(site):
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
        for person,cells,baseline,x in records(site):
            file = person+'.npz'
            raw = baseline+np.einsum('ij,ijkl->ikl',weights,x)
            values = np.stack([source.project(v) for v in raw])
            np.testing.assert_allclose(values.mean(1),.5,atol=2.e-12,rtol=0.)
            files[file] = save(dest/file,ids=cells,pred=values)
        print('Issued',site,flush=True)
    check(program(root)==lock,'Source changed')
    return write(dest/'issued.json',dict(study=1025,names=NAMES,lock=lock,pair=pair,allowed=training,
                 source=source.PINS[index],replay=old['replay'],profiles=profiles,parent=before['pairs'][index],
                 files=files))


if __name__=='__main__':
    dest = Path(sys.argv[1])
    print(issue(dest,int(sys.argv[2]),program(dest),sys.argv[3]))
