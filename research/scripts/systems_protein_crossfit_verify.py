"""Independent 973 replay using the signed 959 and 972 reviewers for earlier arithmetic."""
from pathlib import Path
import gzip
import json
import sys
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from scripts import five_expected_rank_run as prior

if not __debug__:
    raise RuntimeError('Assertions required')
check = prior.checked
PARENT = prior.BASE/'2026-12-19-systems-protein-transplant'
PREVIOUS = '57bcc2f741e38b6885064f90e06a50bfd212bee833ead201c9a3d0ba20b89927'
LOCK = '779ce9aacfe86a22b1282bf1addb241735b4959882206120faf21bf304486679'
NETWORK = '3b8bdda38d34800215648a2671795beab5d06654f0a80ba12aab704804431225'
parent = prior.load_module(PARENT/'verify.py','7b516cfc03eed8ce738ab9ab81019e0fb6e62900c3298ccdef495e5fefc07ea3')
g,s,v,old = parent.g,parent.s,parent.v,parent.s.independent
MODES = ['shift','natural','permuted','displaced','no_residual','visible','no_peer','no_self','mean','no_direct']
NAMES = ['crossfit973']+['crossfit973/'+k for k in MODES[1:]]
ROSTER = ['gradient970','transplant972','resampling971/shift','resampling971/permuted',
          'resampling971/natural','mixtures964/shift','twins959/single']


def masked(x,y,weights):
    """Double precision. Build the joint reference system with explicit common coefficients."""
    forecasts = []
    for w in weights:
        def layer(z,key):
            return z@w[key+'.weight'].T+w[key+'.bias']
        def activate(z,key):
            v = layer(z,key)
            return v*expit(v)
        z = np.stack([r[:128] for r in x])
        hidden = activate(activate(z,'encode.0'),'encode.2')
        start = layer(hidden,'initial')
        phi = np.tanh(layer(hidden,'basis'))
        out = np.empty_like(start)
        for k in range(0,128,32):
            train = [i for i in range(128) if i<k or i>=k+32]
            held = slice(k,k+32)
            origin = phi[:,train].mean(1,keepdims=True)
            measured = y[:,train]
            truth = (rankdata(measured,axis=1)-48.5)/96
            error = truth-start[:,train]
            response = np.concatenate([error,abs(error),measured>0],axis=2)
            offset = response.mean(1,keepdims=True)
            coef = old.joint(phi[:,train]-origin,response-offset)
            change = (phi[:,held]-origin)@coef
            inputs = np.concatenate([hidden[:,held],change,np.repeat(offset,32,1)],axis=2)
            estimate = start[:,held]+change[:,:,:6]+layer(activate(inputs,'decoder.0'),'decoder.2')
            out[:,held] = estimate-estimate.mean(1,keepdims=True)+.5
        forecasts.append(out)
    return np.mean(forecasts,axis=0)


def recover(x,y,held,direct,ends):
    """Form each holdout's centered monomials separately. Pool explicit peer products."""
    def expand(v,p,visible):
        u = v[:,:5]*2/3 if visible else np.column_stack((v[:,:5]*2/3,(p-.5)*3))
        block = np.column_stack([u,*[u[:,i,None]*u[:,i:] for i in range(u.shape[1])]])
        return block-block.mean(0)
    # Torch pooled features are float32. Recreate exact rational visible ranks independently.
    def inputs(a):
        u = a.copy()
        u[:,:5] = np.round(u[:,:5]*2*len(a)/3)*3/(2*len(a))
        return u
    x = list(map(inputs,x))
    observed = np.empty_like(held[0])
    for k in range(0,128,32):
        sub = y[:,k:k+32].astype(float)
        observed[:,k:k+32] = np.sign(sub[:,:,None,:]-sub[:,None,:,:]).sum(2)/62
    rows = []
    for j,k in enumerate([0,1,2,0,0]):
        error = observed-(held[k]-.5)
        if j==3:
            error = error[:,np.arange(128)//32*32+(np.arange(128)-1)%32]
        reference = [np.vstack([expand(u[t:t+32],p[t:t+32],j==4) for t in range(0,128,32)])
                     for u,p in zip(x,held[k],strict=True)]
        products = [(u.T@u,u.T@r) for u,r in zip(reference,error,strict=True)]
        parts = []
        for i,p in enumerate(np.split(direct[k],ends[:-1])):
            query = expand(x[i][128:],p,j==4)
            other = [r for l,r in enumerate(products) if l!=i]
            gram,rhs = products[i]
            eye = np.eye(len(gram))
            own = np.linalg.solve(gram+32*eye,rhs)
            peers = np.linalg.solve(sum(a+12*eye for a,_ in other),sum(b for _,b in other))
            parts.append(np.stack([query@own,query@peers]))
        rows.append(np.concatenate(parts,axis=1))
    return np.stack(rows)


def review_mask(root,sites,note):
    network = prior.read(check(parent.NETWORK/'issued.json',NETWORK))
    assert network['names']==parent.RAW and note['source']==NETWORK and note['lock']==LOCK
    def load(seed,mode):
        name = f'weights{seed}_{mode}.npz'
        with np.load(check(parent.NETWORK/name,network['files'][name])) as f:
            return {k:f[k].astype(float) for k in f.files if k!='trace'}
    weights = [[load(seed,mode) for seed in (5964,6964,7964)] for mode in MODES[:3]]
    report = {}
    for site,people in sites.items():
        x,y,ids,ends = old.cohort(people)
        file = site+'.npz'
        with np.load(check(root/'masked'/file,note['files'][file])) as f:
            np.testing.assert_array_equal(f['ids'],ids)
            np.testing.assert_array_equal(f['ends'],ends)
            held,direct,extra = f['masked'],f['direct'],f['extra']
        with np.load(check(parent.NETWORK/file,network['files'][file])) as f:
            np.testing.assert_array_equal(f['ids'],ids)
            np.testing.assert_array_equal(f['ends'],ends)
            np.testing.assert_array_equal(f['names'],network['names'])
            np.testing.assert_array_equal(f['pred'][[7,5,6]],direct)
        reconstructed = np.stack([masked(x,y,w) for w in weights])
        discrepancy = float(abs(reconstructed-held).max())
        assert discrepancy<2e-5,discrepancy
        # Freeze the checked float32 estimates to isolate the correction replay.
        changes = recover(x,y,held,direct,ends)
        gap = float(abs(changes-extra).max())
        assert gap<2e-6,gap
        report[site] = dict(masked_forecasts=int(held.size),forecast_gap=discrepancy,correction_gap=gap)
        print(site,report[site],flush=True)
    return report


def design(bank,direct,extra):
    a = sum(bank[k] for k in (146,150,154,181))/4
    terms = []
    for block,condition in enumerate((0,1,2,0,0)):
        p = direct[condition]
        for j in range(2):
            z = extra[block,j]
            for t in (z,z*(2*a-1),z*(2*p-1),4*(z*p-z*a)):
                terms.append(t-t.mean(0))
    return np.concatenate([bank,direct,np.stack(terms)])


def selections():
    for k,mode in enumerate(MODES):
        direct = list(range(215))
        if k!=9:
            direct += [[285,286,287,285,285,285,285,285,285][k]]
        start = [288,296,304,312,0,320,288,292,288,288][k]
        count = [8,8,8,8,0,8,4,4,8,8][k]
        yield mode,direct+list(range(215,285))+list(range(start,start+count)),len(direct)


def records(root,site,roster,note,path,receipt):
    file = site+'.npz'
    with np.load(check(root/'masked'/file,note['files'][file])) as f:
        ids,p,q,ends = f['ids'],f['direct'],f['extra'],f['ends']
    start = 0
    for person,stop in zip(roster,ends,strict=True):
        name = person+'.npz'
        with np.load(check(path/name,receipt['files'][name])) as f:
            np.testing.assert_array_equal(f['ids'],ids[start:stop])
            bank = f['bank']
        yield person,ids[start:stop],design(bank,p[:,start:stop],q[:,:,start:stop])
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
    assert receipt['masked']==issued['masked'] and receipt['replay']==parent_fit['replay']
    assert receipt['names']==NAMES and receipt['study']==973
    with np.load(check(folder/'fit.npz',receipt['files']['fit.npz'])) as f:
        weights,gram,denom = f['weights'],f['grams'],f['denom']
        np.testing.assert_array_equal(denom,prior_bank['denom'])
    peak = proof = 0.
    for j,site in enumerate(allowed):
        assert set(prior_bank['inner'][site]['training'])==set(allowed)-{site}
        total = np.zeros((328,328))
        for person,_,features in records(root,site,sites[site],note,path,prior_bank):
            expected = old.ranks(answer(site,person))
            features[:215] -= expected
            features[285:288] -= expected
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
        v.audit.rank_guard(bank[293:])
        gap = max(gap,float(abs(reconstructed-bank[293:]).max()))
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
    assert doc['lock']==LOCK and doc['previous']==PREVIOUS and doc['study']==973
    issue = prior.read(check(root/'issued.json',doc['issue']))
    note = prior.read(check(root/'masked'/'issued.json',issue['masked']))
    previous = g.read_scores(PARENT,PREVIOUS)
    assert issue['parent']==previous['issue'] and issue['names']==NAMES and issue['lock']==LOCK
    assert doc['methods']==previous['methods']+NAMES
    earlier = prior.read(check(PARENT/'issued.json',previous['issue']))
    first,_,sites,answer = s.source()
    assert issue['sites']==list(sites)
    before = g.read_scores(g.PREV,g.PIN)
    states = json.loads(gzip.decompress(check(v.STATES/'scores/comparisons.json.gz',v.EARLIER).read_bytes()))
    historical = json.loads(gzip.decompress(check(v.PREV/'analysis/bounds.json.gz',first['earlier']).read_bytes()))['sites']
    gradients = g.read_scores(g.ROOT,previous['previous'])
    settings = g.definitions(doc['methods'],293,NAMES)
    for key in ROSTER:
        settings[2][key] = (293,key)
    masks = review_mask(root,sites,note)
    fits = []
    reports = {}
    for i,pair_pin in enumerate(issue['pairs']):
        folder = root/str(i)
        fit = prior.read(check(folder/'issued.json',pair_pin))
        layers = g.layers(i,first,states,before,gradients)+[(PARENT,earlier),(folder,fit)]
        path,archive,w,report = audit_fit(root,i,layers,note,issue,sites,answer)
        fits.append(report)
        print('Training replay',i,report,flush=True)
        for site in prior.SITES[2*i:2*i+2]:
            names = {k:doc['sites'][site][k]['winner'] for k in ('previous','adaptive_joint',NAMES[4])}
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
    g.verify_decision(doc,['full','previous','adaptive_joint',NAMES[4],NAMES[3],NAMES[1],NAMES[2]])
    assert sum(a['entries'] for a in reports.values())==140*137562
    output = dict(study=973,score=pin,lock=LOCK,issue=doc['issue'],code=prior.digest(Path(__file__)),
                  masks=masks,fits=fits,sites=reports,decision=doc['decision'])
    print('Verified',prior.write(root/'review.json',output),flush=True)


if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
