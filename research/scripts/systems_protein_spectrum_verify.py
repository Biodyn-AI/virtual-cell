"""Independently replay 1013 neural estimates, calibration certificates and comparisons."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from scripts import five_expected_rank_run as prior


if not __debug__:
    raise RuntimeError('Assertions required')
check = prior.checked
PARENT = prior.BASE/'2026-12-19-systems-protein-distillation'
PREVIOUS = '857bbea1512d731c0e48bdf32325f9888dd7a657376088670af41479942cd742'
LOCK = '95f3a4af53aeb04099be467de48b7b26460090bfd0a8c7028cbd3eb6743194d8'
NETWORK = 'e96547821e946b1c88254d0b753fb49e2804447a46bf1586bdffa45b157dea8d'
NEURAL_PIN = '048671feb07cd97c22bc42bcf8ea8ccef0c78365a561e6532a3de4469f5d2b09'
PLAN = '1e8ad12bd46d6068afcecd6dc34593cdbeb0bb29301a1fb1e11e91a50070588c'
distilled = prior.load_module(prior.REPO/'scripts/systems_protein_distillation_verify.py',
                              '646c903fe1baaf3024cece141631daf8965f1d9e83903706100ac3bb97170085')
original_review = distilled.original_review
previous_review = original_review.previous_review
last_review,earlier = previous_review.last_review,previous_review.earlier
g,s,v,old = earlier.g,earlier.s,earlier.v,earlier.old
MODES = ['joint','axis','no_aux','none','cycle']
NAMES = ['spectrum1013']+['spectrum1013/'+k for k in MODES[1:]]+['spectrum1013/direct_'+k for k in MODES]
REQUIRED = ['full','previous','orderflow991','distillation1005',*NAMES[1:5]]


def forward(x,y,w,mode):
    """Fixed weights in float64. Solve all personal and common effects together."""
    def layer(z,key):
        return z@w[key+'.weight'].T+w[key+'.bias']
    def activation(z,key):
        u = layer(z,key)
        return u*expit(u)
    rng = np.random.default_rng(1013)
    directions = np.hstack([(np.eye(6) if mode=='axis' else np.linalg.qr(rng.standard_normal((6,6)))[0])
                            * (np.pi*k) for k in (.5,1,2,3)])
    np.testing.assert_array_equal(w['w'],directions.astype(np.float32))
    hidden = [activation(activation(a,'encode.0'),'encode.2') for a in x]
    basis = [np.tanh(layer(h,'basis')) for h in hidden]
    z = [a-a[:128].mean(0) for a in basis]
    initial = [layer(a,'initial') for a in hidden]
    rank = (rankdata(y,axis=1)-64.5)/128
    error = rank-np.stack([a[:128] for a in initial])
    if mode=='cycle':
        rank = np.stack([r[:,np.arange(128)-1-j] for j,r in enumerate(rank.transpose(2,0,1))],axis=2)
    wave = np.exp(1j*(rank@directions))
    if mode=='none':
        wave[:] = 0.
    responses = np.concatenate((error,abs(error),y>0,wave.imag,wave.real),axis=2)
    means = responses.mean(1)
    slopes = old.joint(np.stack([a[:128] for a in z]),responses-means[:,None,:])
    forecasts = []
    for h,b,f,c,m in zip(hidden,initial,z,slopes,means,strict=True):
        delta = f[128:]@c
        u = np.column_stack((h[128:],delta,np.broadcast_to(m,delta.shape)))
        d = layer(activation(u,'decode.0'),'rank')
        p = b[128:]+d+delta[:,:6]
        forecasts.append(old.project(p-p.mean(0)+.5))
    return np.vstack(forecasts)


def check_profiles(root,sites,note):
    assert note['study']==1013 and note['names']==MODES and note['sites']==list(sites)
    assert note['lock']==NETWORK and note['plan']==PLAN and note['steps']==3200
    assert note['training']=='7365bdab06031e7496b0be91942a06f2a8f397f1716ef2819047aec8bbcd8d82'
    fits = {}
    for seed,sha in zip((5013,6013),note['fits'],strict=True):
        fit = prior.read(check(root/f'fit{seed}.json',sha))
        assert fit['training']==note['training'] and fit['seed']==seed and fit['lock']==NETWORK
        assert fit['plan']==PLAN and fit['steps']==3200
        for mode in MODES[:4]:
            name = f'weights{seed}_{mode}.npz'
            with np.load(check(root/name,fit['files'][name])) as f:
                trace = f['trace']
                assert trace.shape==(3200,3) and np.isfinite(trace).all() and (trace[:,:2]>0).all()
                assert np.all(trace[:,2]>0) if mode in ('joint','axis') else np.all(trace[:,2]==0)
                fits[seed,mode] = {k:f[k].astype(float) for k in f.files if k!='trace'}
    profiles,report = {},{}
    for site,people in sites.items():
        x,y,ids,ends = old.cohort(people)
        file = site+'.npz'
        with np.load(check(root/'profiles'/file,note['files'][file])) as f:
            assert f['names'].tolist()==MODES
            np.testing.assert_array_equal(ids,f['ids'])
            np.testing.assert_array_equal(ends,f['ends'])
            direct = f['pred']
        gaps = []
        for seed,outputs in zip((5013,6013),direct,strict=True):
            for mode,p in zip(MODES,outputs,strict=True):
                key = 'joint' if mode=='cycle' else mode
                actual = forward(x,y,fits[seed,key],mode)
                gaps.append(float(np.max(abs(actual-p))))
        assert max(gaps)<2e-5,gaps
        report[site] = dict(gap=max(gaps),entries=direct.size)
        profiles[site] = list(zip(np.split(ids,ends[:-1]),np.split(np.mean(direct,0),ends[:-1],axis=1),strict=True))
        print('Network',site,report[site],flush=True)
    return profiles,report


def selections():
    for k,mode in enumerate(MODES):
        yield mode,np.array([*range(215),285,310+k,*range(215,285),*range(286,298)])


def audit_fit(i,layers,note,issued,sites):
    head = layers[3][1]
    folder,receipt = layers[-1]
    path = s.EARLIER/('replay'+str(i))
    prior_bank = prior.read(check(path/'issued.json',head['replay']))
    pair = prior.SITES[2*i:2*i+2]
    allowed = [x for x in sites if x not in pair]
    assert receipt['pair']==prior_bank['pair']==pair and receipt['allowed']==prior_bank['allowed']==allowed
    for site in allowed:
        assert set(prior_bank['inner'][site]['training'])==set(allowed)-{site}
    assert receipt['lock']==LOCK and receipt['source']==prior.digest(layers[3][0]/'issued.json')
    assert receipt['profiles']==issued['profiles'] and receipt['replay']==head['replay']
    assert receipt['names']==NAMES and receipt['study']==1013
    old_folder,saved = layers[-4]
    assert receipt['parent']==prior.digest(old_folder/'issued.json') and saved['allowed']==allowed
    assert saved['pair']==pair and saved['profiles']==prior.digest(original_review.PARENT/'profiles/issued.json')
    with np.load(check(old_folder/'fit.npz',saved['files']['fit.npz'])) as f:
        parent = f['grams']
    with np.load(check(folder/'fit.npz',receipt['files']['fit.npz'])) as f:
        weights,gram,denom = f['weights'],f['grams'],f['denom']
        np.testing.assert_array_equal(denom,prior_bank['denom'])
        np.testing.assert_array_equal(gram[:,:310,:310],parent)
        # Separate marker products were collected as the original input rows streamed past.
        independent = f['independent']
        discrepancy = max(float(abs(gram[:,-5:]-independent).max()),
                          float(abs(gram[:,:,-5:].transpose(0,2,1)-independent).max()))
        assert discrepancy<2e-13
    proof = 0.
    for z,(key,indices) in zip(weights,selections(),strict=True):
        assert not np.delete(z,indices).any()
        q = gram[:,indices,:][:,:,indices]/denom[:,None,None]
        proof = max(proof,v.audit.certificate(q,z[indices],receipt['proofs'][key],True,217))
    return (note,path,prior_bank,weights),dict(gram_gap=discrepancy,certificate=proof,
                                               masses=weights[:,310:].diagonal().tolist())


def reconstructed(info,site,roster,examples):
    note,path,archive,weights = info
    raw = previous_review.records(original_review.PARENT,site,roster,note,path,archive)
    for (name,ids,bank),(matched,direct) in zip(raw,examples,strict=True):
        np.testing.assert_array_equal(ids,matched)
        x = np.concatenate((bank,direct))
        fit = np.stack([old.project(np.einsum('i,ijk->jk',a,x)) for a in weights])
        yield name,ids,np.concatenate((fit,direct))


def replay_site(root,site,roster,layers,info,examples,contributions,answer,methods):
    def risk(name):
        parts = name.split(':')
        alpha = float(parts[0])/100 if len(parts)==2 else .5
        indices = parts[-1].split('+')
        return (alpha*bank[methods.index(indices[0])]+(1-alpha)*bank[methods.index(indices[-1])]-truth)**2
    costs = []
    gap = 0.
    terms = {k:np.zeros(6) for k in contributions}
    for key,ids,estimate in reconstructed(info,site,roster,examples):
        bank = g.gather(layers,key,ids)
        v.audit.rank_guard(bank[343:])
        gap = max(gap,float(abs(estimate-bank[343:]).max()))
        truth = old.ranks(answer(site,key))
        costs.append(v.audit.recover(bank,truth))
        for label,name in contributions.items():
            terms[label] += (risk(name)-risk(NAMES[0])).mean(0)/len(roster)
    assert gap<3e-12,gap
    return np.stack(costs),gap,terms


def verify(root,pin):
    for name,pinned in [('program',NETWORK),('calibration',LOCK)]:
        manifest = check(root/(name+'.sha256'),pinned)
        for line in manifest.read_text().splitlines():
            sha,path = line.split('  ')
            check(root/'repo'/path,sha)
            check(prior.REPO/path,sha)
    doc = g.read_scores(root,pin)
    assert doc['lock']==LOCK and doc['previous']==PREVIOUS and doc['study']==1013
    issue = prior.read(check(root/'issued.json',doc['issue']))
    note = prior.read(check(root/'profiles'/'issued.json',issue['profiles']))
    previous = g.read_scores(PARENT,PREVIOUS)
    assert issue['parent']==previous['issue'] and issue['names']==NAMES and issue['lock']==LOCK
    assert doc['methods']==previous['methods']+NAMES
    last = prior.read(check(PARENT/'issued.json',previous['issue']))
    specialist = g.read_scores(distilled.PARENT,previous['previous'])
    first997 = prior.read(check(distilled.PARENT/'issued.json',specialist['issue']))
    orderflow = g.read_scores(original_review.PARENT,specialist['previous'])
    first991 = prior.read(check(original_review.PARENT/'issued.json',orderflow['issue']))
    costain = g.read_scores(previous_review.PARENT,orderflow['previous'])
    first983 = prior.read(check(previous_review.PARENT/'issued.json',costain['issue']))
    crossfit = g.read_scores(last_review.PARENT,costain['previous'])
    first973 = prior.read(check(last_review.PARENT/'issued.json',crossfit['issue']))
    transplant = g.read_scores(earlier.PARENT,crossfit['previous'])
    penultimate = prior.read(check(earlier.PARENT/'issued.json',transplant['issue']))
    first,_,sites,answer = s.source()
    assert issue['sites']==list(sites)
    before = g.read_scores(g.PREV,g.PIN)
    states = json.loads(gzip.decompress(check(v.STATES/'scores/comparisons.json.gz',v.EARLIER).read_bytes()))
    historical = json.loads(gzip.decompress(check(v.PREV/'analysis/bounds.json.gz',first['earlier']).read_bytes()))['sites']
    gradients = g.read_scores(g.ROOT,transplant['previous'])
    settings = g.definitions(doc['methods'],343,NAMES)
    for key in earlier.ROSTER+earlier.NAMES+last_review.NAMES+previous_review.NAMES+original_review.NAMES+distilled.NAMES:
        settings[2][key] = (343,key)
    for k in [*NAMES[6:],'resampling971/shift']:
        settings[2]['direct/'+k] = (348,k)
    assert issue['profiles']==NEURAL_PIN
    data,profiles = check_profiles(root,sites,note)
    terms991 = prior.read(check(original_review.PARENT/'profiles/issued.json',first991['profiles']))
    fits = []
    reports = {}
    for i,pair_pin in enumerate(issue['pairs']):
        folder = root/str(i)
        fit = prior.read(check(folder/'issued.json',pair_pin))
        parent_folder = PARENT/str(i)
        parent_receipt = prior.read(check(parent_folder/'issued.json',last['pairs'][i]))
        crosspath = last_review.PARENT/str(i)
        crossreceipt = prior.read(check(crosspath/'issued.json',first973['pairs'][i]))
        cost_path = previous_review.PARENT/str(i)
        cost_receipt = prior.read(check(cost_path/'issued.json',first983['pairs'][i]))
        order_path = original_review.PARENT/str(i)
        order_receipt = prior.read(check(order_path/'issued.json',first991['pairs'][i]))
        spec_path = distilled.PARENT/str(i)
        spec_receipt = prior.read(check(spec_path/'issued.json',first997['pairs'][i]))
        layers = g.layers(i,first,states,before,gradients)+[(earlier.PARENT,penultimate),
                                                          (crosspath,crossreceipt),(cost_path,cost_receipt),
                                                          (order_path,order_receipt),(spec_path,spec_receipt),
                                                          (parent_folder,parent_receipt),(folder,fit)]
        info,report = audit_fit(i,layers,terms991,issue,sites)
        fits.append(report)
        print('Training replay',i,report,flush=True)
        for site in prior.SITES[2*i:2*i+2]:
            names = {k:doc['sites'][site][k]['winner'] for k in ('previous','distillation1005','orderflow991',NAMES[5])}
            panel,err,terms = replay_site(root,site,sites[site],layers,info,data[site],names,answer,doc['methods'])
            for k,values in terms.items():
                np.testing.assert_allclose(values,doc['markers'][site][k],atol=2e-13,rtol=0.)
            key = site+'.npy'
            saved = np.load(check(root/'scores'/key,doc['files'][key]))
            gap = float(abs(panel-saved).max())
            assert gap<2e-13
            g.verify_intervals(panel,prior.SITES.index(site),doc,settings,historical[site])
            reports[site] = dict(entries=panel.size,estimate_gap=err,loss_gap=gap,contrasts=len(settings[2]))
            print('Verified',site,reports[site],flush=True)
    g.verify_decision(doc,REQUIRED)
    assert sum(a['entries'] for a in reports.values())==140*186737
    output = dict(study=1013,score=pin,lock=LOCK,issue=doc['issue'],code=prior.digest(Path(__file__)),
                  profiles=profiles,fits=fits,sites=reports,decision=doc['decision'])
    print('Verified',prior.write(root/'review.json',output),flush=True)


if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
