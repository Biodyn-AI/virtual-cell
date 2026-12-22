"""Study 991 numerical replay using signed pair histograms and an independent score path."""
from pathlib import Path
import gzip
import json
import sys
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
from scipy.stats import rankdata

from scripts import five_expected_rank_run as prior


if not __debug__:
    raise RuntimeError('Assertions required')
check = prior.checked
PARENT = prior.BASE/'2026-12-19-systems-protein-costain'
PREVIOUS = '936f52eebee83ba7a97aae7cc0f738d4f545af82b27b36fbbcc571c74f29ea97'
LOCK = '5311cd355c43396921ffddfe32aa42e441f6ef14cfafdf5c233d18e0c28b4b56'
last_review = prior.load_module(prior.REPO/'scripts/systems_protein_costain_verify.py',
                               '0823794eaa2c36a07091d94858d552494e163e60926d408254f6477d71b9a3ee')
earlier = last_review.earlier
g,s,v,old = earlier.g,earlier.s,earlier.v,earlier.old
records = last_review.records
MODES = ['order','displaced','additive','residual','no_order','personal','peers','no_match','mean','no_direct']
NAMES = ['orderflow991']+['orderflow991/'+k for k in MODES[1:]]


def selections():
    subsets = [range(12),range(12,24),[0,1,4,5,8,9],[2,3,6,7,10,11],[],range(4),
               range(4,12),range(8),range(12),range(12)]
    for key,extra in zip(MODES,subsets,strict=True):
        direct = list(range(215))+([] if key=='no_direct' else [285])
        yield key,direct+list(range(215,285))+[286+j for j in extra],len(direct)


def centered(a):
    return 3*((rankdata(a,axis=0)-.5)/len(a)-.5)


def stats(a):
    u = np.log1p(a.astype(float))
    return np.concatenate([u.mean(0),u.std(0),np.mean(u>0,0)])


def dist(table):
    z = table/np.maximum(np.std(table,axis=0),.02)
    return cdist(z,z,'sqeuclidean')/table.shape[1]


def preferences(x,y):
    # Reconstruct donor distances for one marker at a time.
    self = np.eye(len(x))
    visible = dist(np.stack([stats(a) for a in x]))
    matches = []
    ranks = np.stack([centered(a)[:128] for a in x])
    for k in range(6):
        target = y[:,:,k]
        cov = np.stack([(centered(col)[:,None]*row).mean(0) for col,row in zip(target,ranks)])
        table = np.column_stack((np.stack([stats(col[:,None]) for col in target]),cov))
        distance = visible+dist(table)
        np.fill_diagonal(distance,np.inf)
        matches.append(softmax(-distance/2,axis=1))
    w = np.empty((3,6,len(x),len(x)))
    w[0] = self
    w[1] = (1-self)/(len(x)-1)
    w[2] = matches
    signed = [np.sign(row[:,None,:].astype(float)-row[None,:,:]).reshape(-1,6).T.copy()*.5 for row in y]
    return w,signed


def recover(x,y,direct):
    visible = []
    for a in x:
        u = np.log1p(a.astype(float))
        z = (u-u.mean(0))/np.maximum(u.std(0),.3)
        visible.append(np.column_stack((np.clip(z,-3,3),centered(a))))
    v = np.concatenate(visible)
    edges = np.cumsum([len(a) for a in x])
    arms = [preferences(x,ref) for ref in (y,y[:,np.arange(128)-1])]
    rows = np.zeros((2,3,2,len(direct),6))
    for planes in np.random.default_rng(991).normal(size=(32,2,10)):
        projected = (v@planes.T).round(8)
        code = np.zeros(len(projected),int)
        for col in projected.T:
            code = 4*code+np.searchsorted(np.percentile(col,[25,50,75]),col,side='right')
        pieces = np.split(code,edges[:-1])
        pairs = [(16*a[:128,None]+a[None,:128]).ravel() for a in pieces]
        mass = np.stack([np.bincount(i,minlength=256) for i in pairs]).reshape(-1,16,16)
        query = [g[128:] for g in pieces]
        q = np.stack([np.bincount(g,minlength=16)/len(g) for g in query])
        r = mass.sum((0,2))/mass.sum()
        for d,(w,sign) in enumerate(arms):
            terms = np.array([[np.bincount(i,s,minlength=256) for s in donor]
                              for i,donor in zip(pairs,sign)]).reshape(-1,6,16,16)
            h = np.einsum('rmij,jmst->rmist',w,terms)/(8+np.einsum('rmij,jst->rmist',w,mass))
            a = np.einsum('rmist,t->rmis',h,r)
            b = 12*(np.einsum('rmist,it->rmis',h,q)-a+np.einsum('rmis,is->rmi',a,q)[...,None])
            start = 0
            for j,g in enumerate(query):
                for block,field in enumerate([a,b]):
                    rows[d,:,block,start:start+len(g)] += field[:,:,j,:][:,:,g].transpose(0,2,1)
                start += len(g)
    f = rows.reshape(12,len(direct),6)/32
    z = np.empty((24,len(direct),6))
    z[::2],z[1::2] = f,f*(direct*2-1)
    for section in np.split(z,edges[:-1]-128*np.arange(1,len(x)),axis=1):
        section -= section.mean(1,keepdims=True)
    return z


def check_profiles(root,sites,note,earlier_issue):
    original = prior.read(check(PARENT/'profiles'/'issued.json',earlier_issue['profiles']))
    assert note['source']==original['source'] and note['lock']==LOCK and note['study']==991
    manifest = prior.read(check(prior.BANK/'manifest.json',prior.MANIFEST))['sites']
    checks = {}
    for site,people in sites.items():
        name = site+'.npz'
        with np.load(check(root/'profiles'/name,note['files'][name])) as f:
            direct,ids,extra,ends = f['direct'],f['ids'],f['extra'],f['ends']
        with np.load(check(PARENT/'profiles'/name,original['files'][name])) as f:
            for field,value in [('direct',direct),('ids',ids),('ends',ends)]:
                np.testing.assert_array_equal(value,f[field])
        x,y = [],[]
        for person,query in zip(people,np.split(ids,ends[:-1]),strict=True):
            with np.load(check(prior.BANK/'inputs'/(person+'.npz'),manifest[site][person])) as f:
                np.testing.assert_array_equal(query,f['ids'])
                assert not np.intersect1d(query,f['reference_ids']).size
                x.append(np.concatenate([f['x'],f['query']]))
                y.append(f['y'])
        rebuilt = recover(x,np.array(y),direct)
        np.testing.assert_allclose(rebuilt,extra,rtol=0.,atol=2e-12)
        checks[site] = dict(gap=float(np.abs(rebuilt-extra).max()),entries=extra.size)
        print(site,checks[site],flush=True)
    return checks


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
    assert receipt['names']==NAMES and receipt['study']==991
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
        v.audit.rank_guard(bank[313:])
        gap = max(gap,float(abs(reconstructed-bank[313:]).max()))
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
    assert doc['lock']==LOCK and doc['previous']==PREVIOUS and doc['study']==991
    issue = prior.read(check(root/'issued.json',doc['issue']))
    note = prior.read(check(root/'profiles'/'issued.json',issue['profiles']))
    previous = g.read_scores(PARENT,PREVIOUS)
    assert issue['parent']==previous['issue'] and issue['names']==NAMES and issue['lock']==LOCK
    assert doc['methods']==previous['methods']+NAMES
    last = prior.read(check(PARENT/'issued.json',previous['issue']))
    crossfit = g.read_scores(last_review.PARENT,previous['previous'])
    first973 = prior.read(check(last_review.PARENT/'issued.json',crossfit['issue']))
    transplant = g.read_scores(earlier.PARENT,crossfit['previous'])
    penultimate = prior.read(check(earlier.PARENT/'issued.json',transplant['issue']))
    first,_,sites,answer = s.source()
    assert issue['sites']==list(sites)
    before = g.read_scores(g.PREV,g.PIN)
    states = json.loads(gzip.decompress(check(v.STATES/'scores/comparisons.json.gz',v.EARLIER).read_bytes()))
    historical = json.loads(gzip.decompress(check(v.PREV/'analysis/bounds.json.gz',first['earlier']).read_bytes()))['sites']
    gradients = g.read_scores(g.ROOT,transplant['previous'])
    settings = g.definitions(doc['methods'],313,NAMES)
    for key in earlier.ROSTER+earlier.NAMES+last_review.NAMES:
        settings[2][key] = (313,key)
    profiles = check_profiles(root,sites,note,last)
    fits = []
    reports = {}
    for i,pair_pin in enumerate(issue['pairs']):
        folder = root/str(i)
        fit = prior.read(check(folder/'issued.json',pair_pin))
        parent_folder = PARENT/str(i)
        parent_receipt = prior.read(check(parent_folder/'issued.json',last['pairs'][i]))
        crosspath = last_review.PARENT/str(i)
        crossreceipt = prior.read(check(crosspath/'issued.json',first973['pairs'][i]))
        layers = g.layers(i,first,states,before,gradients)+[(earlier.PARENT,penultimate),
                                                          (crosspath,crossreceipt),
                                                          (parent_folder,parent_receipt),(folder,fit)]
        path,archive,w,report = audit_fit(root,i,layers,note,issue,sites,answer)
        fits.append(report)
        print('Training replay',i,report,flush=True)
        for site in prior.SITES[2*i:2*i+2]:
            names = {k:doc['sites'][site][k]['winner'] for k in ('previous','costain983',NAMES[4])}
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
    g.verify_decision(doc,['full','previous','costain983',NAMES[1],NAMES[2],NAMES[4],NAMES[7]])
    assert sum(a['entries'] for a in reports.values())==140*156332
    output = dict(study=991,score=pin,lock=LOCK,issue=doc['issue'],code=prior.digest(Path(__file__)),
                  profiles=profiles,fits=fits,sites=reports,decision=doc['decision'])
    print('Verified',prior.write(root/'review.json',output),flush=True)


if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
