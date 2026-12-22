"""Independent 983 replay via direct conditional tables and signed earlier reviewers."""
from itertools import product
from pathlib import Path
import gzip
import json
import sys
import numpy as np
from scipy.stats import rankdata

from scripts import five_expected_rank_run as prior


if not __debug__:
    raise RuntimeError('Assertions required')
check = prior.checked
PARENT = prior.BASE/'2026-12-19-systems-protein-crossfit'
PREVIOUS = '1827fd0588da759e8a8622b49ba06ee122107c7b7d21341989ebf637435fdd6e'
LOCK = '5a5932ab11fed8333d6527a9b32d6171b78b9bb4115f68de03588578c919958f'
earlier = prior.load_module(prior.REPO/'scripts/systems_protein_crossfit_verify.py',
                            'c5d943a4ec2a64f005dc721f6b943b0bc5d26e8ff20b23c2cac71b5b96ca8627')
g,s,v,old = earlier.g,earlier.s,earlier.v,earlier.old
MODES = ['joint','displaced','pair','remainder','no_stain','personal','peers','detect','mean','no_direct']
NAMES = ['costain983']+['costain983/'+k for k in MODES[1:]]
FIVE = np.array(list(product([0,1],repeat=5)))


def conditional(binary,ranks,p):
    """Count target events in all 32 patterns of the other five indicators."""
    additive = np.zeros_like(p)
    joint = np.zeros_like(p)
    for j in range(6):
        on = binary[:,j]
        if on.all() or not on.any():
            continue
        others = [k for k in range(6) if k!=j]
        shift = ranks[on,j].mean()-ranks[~on,j].mean()
        code = binary[:,others]@np.array([16,8,4,2,1])
        freq = np.bincount(code,minlength=32)
        active = np.bincount(code[on],minlength=32)
        w = np.exp((p[:,others]-.5)@(6*FIVE.T))
        joint[:,j] = ((w@active)/(w@freq)-on.mean())*shift
        for k in others:
            # Marginalize the other four bits before applying this single tilt.
            cells = binary[:,k]
            factor = np.exp(6*p[:,k]-3)
            updated = ((cells&on).sum()*factor+(~cells&on).sum())/(cells.sum()*factor+(~cells).sum())
            additive[:,j] += (updated-on.mean())*shift
    return additive,3*(joint-additive)


def recover(y,i,p):
    terms = []
    for moved in (False,True):
        offsets = 17*np.arange(6) if moved else np.zeros(6,int)
        counts = y[:,(np.arange(128)[:,None]-offsets)%128,np.arange(6)]
        ranks = (rankdata(counts,axis=1)-.5)/128
        for indices in ([i],[k for k in range(len(y)) if k!=i]):
            r = np.vstack(ranks[indices])
            b = np.vstack(counts[indices])>0
            for status in (b,r>.5,r>.75):
                terms.extend(conditional(status,r,p))
    return np.stack([t-t.mean(axis=0) for t in terms])


def check_profiles(root,sites,note,earlier_issue):
    original = prior.read(check(PARENT/'masked'/'issued.json',earlier_issue['masked']))
    assert note['source']==earlier_issue['masked'] and note['lock']==LOCK and note['study']==983
    stats = {}
    for site,people in sites.items():
        name = site+'.npz'
        with np.load(check(root/'profiles'/name,note['files'][name])) as f:
            direct,ids,extra,ends = f['direct'],f['ids'],f['extra'],f['ends']
        with np.load(check(PARENT/'masked'/name,original['files'][name])) as f:
            np.testing.assert_array_equal(direct,f['direct'][0])
        _,y,cells,limits = old.cohort(people)
        np.testing.assert_array_equal(ids,cells)
        np.testing.assert_array_equal(ends,limits)
        peak = 0.
        for j,(p,record) in enumerate(zip(np.split(direct,ends[:-1]),np.split(extra,ends[:-1],axis=1),strict=True)):
            rebuilt = recover(y,j,p)
            np.testing.assert_allclose(rebuilt,record,rtol=0.,atol=2.e-13)
            peak = max(peak,float(abs(rebuilt-record).max()))
        stats[site] = dict(gap=peak,entries=extra.size)
        print(site,stats[site],flush=True)
    return stats


def selections():
    subsets = [range(12),range(12,24),range(0,12,2),range(1,12,2),[],range(6),
               range(6,12),[0,1,6,7],range(12),range(12)]
    for key,extra in zip(MODES,subsets,strict=True):
        direct = list(range(215))+([] if key=='no_direct' else [285])
        yield key,direct+list(range(215,285))+[286+j for j in extra],len(direct)


def records(root,site,roster,note,path,receipt):
    file = site+'.npz'
    with np.load(check(root/'profiles'/file,note['files'][file])) as f:
        ids,p,q,ends = f['ids'],f['direct'],f['extra'],f['ends']
    start = 0
    for person,stop in zip(roster,ends,strict=True):
        name = person+'.npz'
        with np.load(check(path/name,receipt['files'][name])) as f:
            np.testing.assert_array_equal(f['ids'],ids[start:stop])
            bank = f['bank']
        yield person,ids[start:stop],np.vstack((bank,p[None,start:stop],q[:,start:stop]))
        start = stop


def audit_fit(root,i,layers,note,issued,sites,answer):
    parent_fit = layers[3][1]
    folder,receipt = layers[-1]
    path = s.EARLIER/('replay'+str(i))
    prior_bank = prior.read(check(path/'issued.json',parent_fit['replay']))
    pair = prior.SITES[2*i:2*i+2]
    allowed = [x for x in sites if x not in pair]
    assert receipt['pair']==prior_bank['pair']==pair and receipt['allowed']==prior_bank['allowed']==allowed
    assert receipt['lock']==LOCK and receipt['source']==prior.digest(layers[3][0]/'issued.json')
    assert receipt['profiles']==issued['profiles'] and receipt['replay']==parent_fit['replay']
    assert receipt['names']==NAMES and receipt['study']==983
    with np.load(check(folder/'fit.npz',receipt['files']['fit.npz'])) as f:
        weights,gram,denom = f['weights'],f['grams'],f['denom']
        np.testing.assert_array_equal(denom,prior_bank['denom'])
    peak = proof = 0.
    for j,site in enumerate(allowed):
        assert set(prior_bank['inner'][site]['training'])==set(allowed)-{site}
        total = np.zeros((310,310))
        for person,_,features in records(root,site,sites[site],note,path,prior_bank):
            expected = old.ranks(answer(site,person))
            features[:215] -= expected
            features[285] -= expected
            total += sum(x@x.T for x in features.transpose(2,0,1))/expected.size
        peak = max(peak,float(abs(total/len(sites[site])-gram[j]).max()))
    assert peak<2e-13,peak
    for z,(key,indices,width) in zip(weights,selections(),strict=True):
        assert not np.delete(z,indices).any()
        q = gram[:,indices,:][:,:,indices]/denom[:,None,None]
        proof = max(proof,v.audit.certificate(q,z[indices],receipt['proofs'][key],key!='mean',width))
    return path,prior_bank,weights,dict(gram_gap=peak,certificate=proof)


def replay_site(root,site,roster,layers,note,path,prior_bank,w,contributions,answer,methods):
    def risk(name):
        parts = name.split(':')
        alpha = float(parts[0])/100 if len(parts)==2 else .5
        indices = parts[-1].split('+')
        return (alpha*bank[methods.index(indices[0])]+(1-alpha)*bank[methods.index(indices[-1])]-truth)**2
    costs = []
    gap = 0.
    terms = {k:np.zeros(6) for k in contributions}
    for key,ids,x in records(root,site,roster,note,path,prior_bank):
        bank = g.gather(layers,key,ids)
        reconstructed = np.stack([old.project(np.einsum('i,ijk->jk',a,x)) for a in w])
        v.audit.rank_guard(bank[303:])
        gap = max(gap,float(abs(reconstructed-bank[303:]).max()))
        truth = old.ranks(answer(site,key))
        costs.append(v.audit.recover(bank,truth))
        for label,name in contributions.items():
            terms[label] += (risk(name)-risk(NAMES[0])).mean(0)/len(roster)
    assert gap<3e-12,gap
    return np.stack(costs),gap,terms


def verify(root,pin):
    check(root/'program.sha256',LOCK)
    for line in (root/'program.sha256').read_text().splitlines():
        sha,path = line.split('  ')
        check(root/'repo'/path,sha)
        check(prior.REPO/path,sha)
    doc = g.read_scores(root,pin)
    assert doc['lock']==LOCK and doc['previous']==PREVIOUS and doc['study']==983
    issue = prior.read(check(root/'issued.json',doc['issue']))
    note = prior.read(check(root/'profiles'/'issued.json',issue['profiles']))
    previous = g.read_scores(PARENT,PREVIOUS)
    assert issue['parent']==previous['issue'] and issue['names']==NAMES and issue['lock']==LOCK
    assert doc['methods']==previous['methods']+NAMES
    last = prior.read(check(PARENT/'issued.json',previous['issue']))
    transplant = g.read_scores(earlier.PARENT,previous['previous'])
    penultimate = prior.read(check(earlier.PARENT/'issued.json',transplant['issue']))
    first,_,sites,answer = s.source()
    assert issue['sites']==list(sites)
    before = g.read_scores(g.PREV,g.PIN)
    states = json.loads(gzip.decompress(check(v.STATES/'scores/comparisons.json.gz',v.EARLIER).read_bytes()))
    historical = json.loads(gzip.decompress(check(v.PREV/'analysis/bounds.json.gz',first['earlier']).read_bytes()))['sites']
    gradients = g.read_scores(g.ROOT,transplant['previous'])
    settings = g.definitions(doc['methods'],303,NAMES)
    for key in earlier.ROSTER+earlier.NAMES:
        settings[2][key] = (303,key)
    profiles = check_profiles(root,sites,note,last)
    fits = []
    reports = {}
    for i,pair_pin in enumerate(issue['pairs']):
        folder = root/str(i)
        fit = prior.read(check(folder/'issued.json',pair_pin))
        parent_folder = PARENT/str(i)
        parent_receipt = prior.read(check(parent_folder/'issued.json',last['pairs'][i]))
        layers = g.layers(i,first,states,before,gradients)+[(earlier.PARENT,penultimate),
                                                          (parent_folder,parent_receipt),(folder,fit)]
        path,archive,w,report = audit_fit(root,i,layers,note,issue,sites,answer)
        fits.append(report)
        print('Training replay',i,report,flush=True)
        for site in prior.SITES[2*i:2*i+2]:
            names = {k:doc['sites'][site][k]['winner'] for k in ('previous','crossfit973',NAMES[4])}
            panel,err,terms = replay_site(root,site,sites[site],layers,note,path,archive,w,names,answer,doc['methods'])
            for k,values in terms.items():
                np.testing.assert_allclose(values,doc['markers'][site][k],atol=2e-13,rtol=0.)
            key = site+'.npy'
            saved = np.load(check(root/'scores'/key,doc['files'][key]))
            gap = float(abs(panel-saved).max())
            assert gap<2e-13
            g.verify_intervals(panel,prior.SITES.index(site),doc,settings,historical[site])
            reports[site] = dict(entries=panel.size,estimate_gap=err,loss_gap=gap,contrasts=len(settings[2]))
            print('Verified',site,reports[site],flush=True)
    g.verify_decision(doc,['full','previous','crossfit973',NAMES[4],NAMES[1],NAMES[2]])
    assert sum(a['entries'] for a in reports.values())==140*146797
    output = dict(study=983,score=pin,lock=LOCK,issue=doc['issue'],code=prior.digest(Path(__file__)),
                  profiles=profiles,fits=fits,sites=reports,decision=doc['decision'])
    print('Verified',prior.write(root/'review.json',output),flush=True)


if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
