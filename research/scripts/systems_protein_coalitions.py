"""1031. Transfer individual protein effects and their Shapley–Taylor interactions."""
from pathlib import Path
import sys
import numpy as np
from scripts import systems_protein_coalitions_profiles as net
from scripts import systems_protein_orderflow as bank
from scripts.five_expected_rank_run import checked,check,read,write,digest

source,prior,base,save = bank.source,bank.prior,bank.base,bank.save
ROOT = prior.BASE/'2026-12-19-systems-protein-recalibration'
ISSUE = '8c0a24818d2bc299db7ff957124b1f2eaee22cb235feb8a0fba850ae360ffbe5'
START = prior.BASE/'2026-12-19-systems-protein-orderflow'
CENTER = 'b46a21bab5acb0784e54f1aa074ff1c3460172889b4917fd2b4401fd0c4df148'
NETWORK = '3907e9df7488c2a01057d4ad7d3028417bd5f8afe06d9cdd65358c4099ed419a'
VARIANTS = ('no_pairs','pooled','no_experts','no_anchor','coarse','fine','displaced','shared','no_residual')
NAMES = ['coalitions1031',*['coalitions1031/'+k for k in VARIANTS]]
REQUIRED = ['full','previous','orderflow991','recalibration1025',*NAMES[1:]]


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
    check(note['lock']==NETWORK and note['study']==1031 and note['plan']==net.PLAN and
          note['source']==prior.MANIFEST and note['resolutions']==[3,6],'Visible bins')
    return note


def features(anchor,bank,groups):
    check(bank.shape==(310,*anchor.shape) and groups.shape==(2,len(anchor),5),'Shape')
    views = [anchor,bank[[146,150,154,181]].mean(0)-anchor,
             bank[96]-anchor,bank[53]-anchor,bank[285]-anchor]
    y = np.hstack(views)
    a,b = (net.split(g,y) for g in groups)
    displaced = sum(net.split(np.roll(g,1,axis=0),y) for g in groups)/2
    parts = np.stack([(a+b)/2,a,b,displaced])
    np.testing.assert_allclose(parts.sum(1),np.broadcast_to(y-y.mean(0),(4,*y.shape)),atol=2.e-12,rtol=0.)
    check(abs(parts.mean(2)).max()<2.e-12,'Centered terms')
    return parts.reshape(4,16,len(y),5,6).transpose(0,4,2,3,1).reshape(4,6,len(y),80)


def variants():
    """Each column maps one fitted effect into the common bank of 80 features."""
    identity = np.eye(80)
    pooled = np.ones((16,1))
    main = np.zeros((16,7))
    main[:5,:5] = np.eye(5)
    main[5:15,5] = 1.
    main[15,6] = 1.
    maps = {'no_pairs':np.kron(np.eye(5),main),'pooled':np.kron(np.eye(5),pooled),
            'no_experts':identity[:,:16],'no_anchor':identity[:,16:],
            'no_residual':identity[:,np.arange(80)%16!=15]}
    for mode in ('full',*VARIANTS):
        yield {'coarse':1,'fine':2,'displaced':3}.get(mode,0),maps.get(mode,identity),mode!='shared'


def cross(x,error):
    n = len(error)
    direction = np.broadcast_to(error.T[None,:,:,None],(4,6,n,1))
    rows = np.concatenate([direction,x],axis=-1)
    def product(z):
        return z.swapaxes(-1,-2)@z/n
    return product(rows),product(rows[:,:,::2])+product(rows[:,:,1::2])


def solve(grams):
    check(grams.shape==(4,4,6,81,81),'Training products')
    normalizer = grams[:,0,:,0,0].mean(1)
    check(normalizer.min()>0.,'Baseline loss')
    scaled = (grams/normalizer[:,None,None,None,None]).mean(0)/6
    fits = []
    for mode,mapping,specific in variants():
        d = mapping.shape[1]
        a = np.eye(d*(7 if specific else 1))*.01
        b = np.zeros(len(a))
        for marker,q in enumerate(scaled[mode]):
            block = mapping.T@q[1:,1:]@mapping
            rhs = -mapping.T@q[1:,0]
            a[:d,:d] += block
            b[:d] += rhs
            if specific:
                loc = slice((marker+1)*d,(marker+2)*d)
                a[:d,loc] += block/3
                a[loc,:d] += block/3
                a[loc,loc] += block/9
                b[loc] += rhs/3
        beta = np.linalg.solve(a,b)
        combined = np.tile(beta[:d],(6,1))
        if specific:
            combined += beta[d:].reshape(6,d)/3
        fits.append(combined@mapping.T)
    return np.stack(fits)


def forecast(weights,baseline,x):
    raw = []
    for w,(mode,_,_) in zip(weights,variants(),strict=True):
        change = np.einsum('mnd,md->nm',x[mode],w)
        raw.append(source.project(baseline+change))
    return np.stack(raw)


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
            ids,ends,groups = f['ids'],f['ends'],f['groups']
            check(ends[-1]==len(ids) and groups.shape==(2,len(ids),5),'Aligned groups')
        rows = bank.records(START,site,sites[site],archive_note,archive,replay)
        start = 0
        for (person,cells,old_x),stop in zip(rows,ends,strict=True):
            loc = slice(start,stop)
            start = stop
            np.testing.assert_array_equal(cells,ids[loc])
            baseline = (anchor@old_x.reshape(310,-1)).reshape(-1,6)
            x = features(baseline,old_x,groups[:,loc])
            yield person,cells,baseline,x

    reader = base.reader()
    grams = np.zeros((4,4,6,81,81))
    independent = np.zeros_like(grams)
    for j,site in enumerate(training):
        for person,_,baseline,x in records(site):
            error = baseline-base.targets(reader,training,site,person)
            block,audit = cross(x,error)
            grams[j] += block/len(sites[site])
            independent[j] += audit/len(sites[site])
        np.testing.assert_allclose(grams[j,:,:,0,0].mean(1),expected[j],atol=2.e-13,rtol=0.)
        print('Training',site,flush=True)
    np.testing.assert_allclose(grams,independent,atol=2.e-13,rtol=0.)
    weights = solve(grams)
    dest = root/str(index)
    dest.mkdir()
    files = {'fit.npz':save(dest/'fit.npz',weights=weights,grams=grams,independent=independent)}
    for site in pair:
        for person,cells,baseline,x in records(site):
            file = person+'.npz'
            values = forecast(weights,baseline,x)
            np.testing.assert_allclose(values.mean(1),.5,atol=2.e-12,rtol=0.)
            files[file] = save(dest/file,ids=cells,pred=values)
        print('Issued',site,flush=True)
    check(program(root)==lock,'Source changed')
    return write(dest/'issued.json',dict(study=1031,names=NAMES,lock=lock,pair=pair,allowed=training,
                 source=source.PINS[index],replay=old['replay'],profiles=profiles,parent=before['pairs'][index],
                 files=files))


if __name__=='__main__':
    dest = Path(sys.argv[1])
    print(issue(dest,int(sys.argv[2]),program(dest),sys.argv[3]))
