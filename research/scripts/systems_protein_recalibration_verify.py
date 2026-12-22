"""1025. Independent masked-rank reconstruction and complete paired assessment."""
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
PARENT = prior.BASE/'2026-12-19-systems-protein-marginals'
PREVIOUS = 'ea1a889764a7986a2af6b06f22e9dcde62df43484e854b63624a65f07ffc94f1'
LOCK = 'f9db54d55cd2a16b2f647c898aba36a92f0e758f7998e336c32aff69df7c53c9'
NETWORK = '9d3f03bcff278c38c3dba1cfd834d5e302c3cfda55110e0b3ee8fdffb780f927'
NEURAL_PIN = '8ac01638b9c9f465fd472ed7f3022ad17679c7aa1e6bad24264daf560178c817'
PLAN = 'c2e8d3a514fee237fcddc143e95f20ee6eac6900619a6049a936832ae6a31467'
MASK = 'fd68d76008353c538cee079a34c8111bb2d9a5a77438c72dfc7489dacceebe1f'
marginal = prior.load_module(prior.REPO/'scripts/systems_protein_marginals_verify.py',
                             '4ebc632529405c81eeb9e8ac0bfe31323764976ada71bb7ec1a96e04a2dee36a')
spectral = marginal.spectral
distilled = spectral.distilled
original_review = distilled.original_review
previous_review = original_review.previous_review
last_review,earlier = previous_review.last_review,previous_review.earlier
g,s,v,old = earlier.g,earlier.s,earlier.v,earlier.old
MODES = ['joint','displaced','no_states','midpoint','point']
NAMES = ['recalibration1025']+['recalibration1025/'+k for k in [
    'no_coverage','no_reliability','displaced','personal','peers','no_states','midpoint','point','shared']]
REQUIRED = ['full','previous','orderflow991','marginals1020','marginals1020/no_shape',*NAMES[1:]]


def forward(x,y,w):
    """Fixed weights in float64. Solve all personal and common effects together."""
    def layer(z,key):
        return z@w[key+'.weight'].T+w[key+'.bias']
    def activation(z,key):
        u = layer(z,key)
        return u*expit(u)
    directions = np.hstack([np.eye(6)*(np.pi*k) for k in (.5,1,2,3)])
    np.testing.assert_array_equal(w['w'],directions.astype(np.float32))
    hidden = [activation(activation(a,'encode.0'),'encode.2') for a in x]
    basis = [np.tanh(layer(h,'basis')) for h in hidden]
    z = [a-a[:96].mean(0) for a in basis]
    initial = [layer(a,'initial') for a in hidden]
    rank = (rankdata(y,axis=1)-48.5)/96
    error = rank-np.stack([a[:96] for a in initial])
    wave = np.exp(1j*(rank@directions))
    responses = np.concatenate((error,abs(error),y>0,wave.imag,wave.real),axis=2)
    means = responses.mean(1)
    slopes = old.joint(np.stack([a[:96] for a in z]),responses-means[:,None,:])
    forecasts,knots = [],[]
    for h,b,f,c,m in zip(hidden,initial,z,slopes,means,strict=True):
        delta = f[96:]@c
        u = np.column_stack((h[96:],delta,np.broadcast_to(m,delta.shape)))
        logits = layer(activation(u,'decode.0'),'shape').reshape(-1,6,8)
        direction = np.arange(7,-8,-2)/16
        logits += (b[96:]+delta[:,:6])[:,:,None]*direction/np.mean(direction**2)
        positive = np.exp(logits-logits.max(axis=-1,keepdims=True))
        curve = np.cumsum(.00625+.95*positive/positive.sum(axis=-1,keepdims=True),axis=-1)[:,:,:-1]
        p,curve = marginal.integrate(curve)
        forecasts.append(p)
        knots.append(curve)
    return np.stack(forecasts),np.stack(knots)


def predict(x,y,weights):
    slices = []
    for fold in range(4):
        test = np.arange(32*fold,32*fold+32)
        train = np.delete(np.arange(128),test)
        visible = [a[np.r_[train,test]] for a in x]
        rows = [forward(visible,y[:,train],w) for w in weights]
        slices.append(tuple(np.mean(u,axis=0) for u in zip(*rows,strict=True)))
    return tuple(np.concatenate(u,axis=1) for u in zip(*slices,strict=True))


def features(y,ref,query,ends):
    n = len(y)
    r,u,q = ref
    qr,qu,qq = query
    out = np.empty((5,4,len(qr),6))
    def state(j,r0,u0,q0):
        width = q0[:,j,6]-q0[:,j,0]-.75
        return np.column_stack([np.ones(len(r0)),3*r0-1.5,4*(r0[:,j]-u0[:,j]),4*width,
                                4*(q0[:,j,3]-r0[:,j]),8*(r0[:,j]-.5)*width])
    prob = np.arange(1,8)/8
    for j in range(6):
        actual = y[:,:,j].reshape(n,4,32)
        lo = np.mean(actual[:,:,:,None]>actual[:,:,None,:],axis=-1).reshape(n,128)
        hi = np.mean(actual[:,:,:,None]>=actual[:,:,None,:],axis=-1).reshape(n,128)
        point = (lo+hi)/2
        knots = q[:,:,j]
        # Here positive deviations shift the expected ranks up, reversing the
        # sign of the raw coverage error in the original implementation.
        coverage = prob-((knots-lo[...,None])/(hi-lo)[...,None]).clip(0,1)
        mid = prob-(point[...,None]<=knots)
        score = 100*(point-(r[:,:,j]+u[:,:,j])/2)*(r[:,:,j]-u[:,:,j])
        b = np.concatenate([coverage,score[...,None],mid,(point-r[:,:,j])[...,None]],axis=-1)
        displaced = np.roll(b.reshape(n,4,32,16),1,axis=2).reshape(n,128,16)
        both = np.concatenate([b,displaced],axis=2)
        a = np.stack([state(j,r[i],u[i],q[i]) for i in range(n)])
        for i,(l,h) in enumerate(zip(np.r_[0,ends[:-1]],ends,strict=True)):
            x = state(j,qr[l:h],qu[l:h],qq[l:h])
            curve = np.column_stack([np.zeros(h-l),qq[l:h,j],np.ones(h-l)])
            width = (curve[:,2:]-curve[:,:-2])/2
            for k,selected in enumerate(([i],np.delete(np.arange(n),i))):
                z = a[selected].reshape(-1,11)
                response = both[selected].reshape(-1,32)
                slopes = np.linalg.solve(z.T@z+np.eye(11)*len(z)/5,z.T@response)
                loc = x@slopes
                constant = np.broadcast_to(response.mean(0)/1.2,loc.shape)
                for mode,terms in enumerate((loc,loc[:,16:],constant,loc,loc)):
                    shift = terms[:,8:15] if mode==3 else terms[:,:7]
                    out[mode,2*k,l:h,j] = terms[:,15] if mode==4 else np.sum(shift*width,axis=1)
                    out[mode,2*k+1,l:h,j] = np.tanh(terms[:,7])*(qr[l:h,j]-qu[l:h,j])
    return out


def check_profiles(root,sites,note):
    assert note['study']==1025 and note['names']==MODES and note['masked']==MASK
    assert note['lock']==NETWORK and note['plan']==PLAN and note['source']==marginal.NEURAL_PIN
    profile = prior.read(check(PARENT/'profiles/issued.json',note['source']))
    measured = prior.read(check(last_review.PARENT/'masked/issued.json',MASK))
    weights = []
    for seed,sha in zip((5013,6013),profile['fits'],strict=True):
        fit = prior.read(check(PARENT/f'fit{seed}.json',sha))
        assert fit['training']==profile['training'] and fit['seed']==seed and fit['lock']==marginal.NETWORK
        name = f'weights{seed}_balanced.npz'
        with np.load(check(PARENT/name,fit['files'][name])) as f:
            weights.append({k:f[k].astype(float) for k in f.files if k!='trace'})
    profiles,report = {},{}
    for site,people in sites.items():
        x,y,ids,ends = old.cohort(people)
        file = site+'.npz'
        with np.load(check(root/'profiles'/file,note['files'][file])) as f:
            np.testing.assert_array_equal(ids,f['ids'])
            np.testing.assert_array_equal(ends,f['ends'])
            direct,r,q,extra = f['direct'],f['r'],f['q'],f['extra']
        with np.load(check(PARENT/'profiles'/file,profile['files'][file])) as f:
            np.testing.assert_array_equal(ids,f['ids'])
            np.testing.assert_array_equal(direct,f['pred'][:,0].mean(0))
            knots = f['knots'][0]
        with np.load(check(last_review.PARENT/'masked'/file,measured['files'][file])) as f:
            np.testing.assert_array_equal(ids,f['ids'])
            u,shift = f['masked'][0],f['direct'][0]
        mean,curves = predict(x,y,weights)
        err = float(abs(mean-r).max())
        qerr = float(abs(curves-q).max())
        assert err<2.e-5 and qerr<3.e-5,(err,qerr)
        audit = features(y,(r,u,q),(direct,shift,knots),ends)
        gap = float(abs(audit-extra).max())
        assert gap<2.e-12,gap
        report[site] = dict(gap=err,curve_gap=qerr,terms_gap=gap,entries=r.size,knots=q.size,terms=extra.size)
        profiles[site] = list(zip(np.split(ids,ends[:-1]),np.split(direct,ends[:-1]),
                                  np.split(extra,ends[:-1],axis=2),strict=True))
        print('Network',site,report[site],flush=True)
    return profiles,report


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
    assert receipt['names']==NAMES and receipt['study']==1025
    old_folder,saved = layers[-6]
    assert receipt['parent']==prior.digest(old_folder/'issued.json') and saved['allowed']==allowed
    assert saved['pair']==pair and saved['profiles']==prior.digest(original_review.PARENT/'profiles/issued.json')
    with np.load(check(old_folder/'fit.npz',saved['files']['fit.npz'])) as f:
        anchor = f['weights'][0]
        expected = np.einsum('i,nij,j->n',anchor,f['grams'],anchor)
    with np.load(check(folder/'fit.npz',receipt['files']['fit.npz'])) as f:
        weights,gram,alternate = f['weights'],f['grams'],f['independent']
    np.testing.assert_allclose(gram[:,:,0,0],np.tile(expected[:,None],(1,10)),rtol=0.,atol=2.e-13)
    discrepancy = float(abs(gram-alternate).max())
    assert discrepancy<2e-13
    proof = 0.
    for k,beta in enumerate(weights):
        # The alternate products were computed separately by protein during fitting.
        q = sum(m/m[0,0] for m in alternate[:,k])/4
        system = q[1:,1:]+np.eye(42)/500
        assert np.linalg.eigvalsh(system).min()>.001999999
        optimum = np.linalg.lstsq(system,-q[0,1:],rcond=None)[0]
        proof = max(proof,float(abs(optimum-beta).max()))
    assert proof<1.e-10
    return (note,path,prior_bank,weights,anchor),dict(gram_gap=discrepancy,solution_gap=proof)


def correct(weights,a,shift,direct,extra):
    estimates = []
    for i,k in enumerate([0,0,0,1,0,0,2,3,4,0]):
        w = weights[i]
        coefficients = w[:6]+(w[6:].reshape(6,6) if i!=9 else np.zeros((6,6)))
        selected = extra[k].copy()
        if i in (1,2):
            selected[(i-1)::2] = 0.
        if i==4:
            selected[2:] = 0.
        if i==5:
            selected[:2] = 0.
        terms = np.stack([direct-shift,direct-a,*selected])
        delta = np.sum(terms*coefficients.T[:,None,:],axis=0)
        estimates.append(old.project(a+delta-delta.mean(0)))
    return np.stack(estimates)


def reconstructed(info,site,roster,examples):
    note,path,archive,weights,anchor = info
    raw = previous_review.records(original_review.PARENT,site,roster,note,path,archive)
    for (name,ids,bank),(matched,direct,extra) in zip(raw,examples,strict=True):
        np.testing.assert_array_equal(ids,matched)
        a = np.einsum('i,ijk->jk',anchor,bank)
        yield name,ids,correct(weights,a,bank[285],direct,extra)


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
        v.audit.rank_guard(bank[363:])
        gap = max(gap,float(abs(estimate-bank[363:]).max()))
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
    assert doc['lock']==LOCK and doc['previous']==PREVIOUS and doc['study']==1025
    issue = prior.read(check(root/'issued.json',doc['issue']))
    note = prior.read(check(root/'profiles'/'issued.json',issue['profiles']))
    previous = g.read_scores(PARENT,PREVIOUS)
    assert issue['parent']==previous['issue'] and issue['names']==NAMES and issue['lock']==LOCK
    assert doc['methods']==previous['methods']+NAMES
    last = prior.read(check(PARENT/'issued.json',previous['issue']))
    spectrum = g.read_scores(marginal.PARENT,previous['previous'])
    first1013 = prior.read(check(marginal.PARENT/'issued.json',spectrum['issue']))
    distillation = g.read_scores(spectral.PARENT,spectrum['previous'])
    first1005 = prior.read(check(spectral.PARENT/'issued.json',distillation['issue']))
    specialist = g.read_scores(distilled.PARENT,distillation['previous'])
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
    settings = g.definitions(doc['methods'],363,NAMES)
    for key in earlier.ROSTER+earlier.NAMES+last_review.NAMES+previous_review.NAMES+original_review.NAMES+distilled.NAMES+spectral.NAMES+marginal.NAMES:
        settings[2][key] = (363,key)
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
        dist_path = spectral.PARENT/str(i)
        dist_receipt = prior.read(check(dist_path/'issued.json',first1005['pairs'][i]))
        spectrum_path = marginal.PARENT/str(i)
        spectrum_receipt = prior.read(check(spectrum_path/'issued.json',first1013['pairs'][i]))
        layers = g.layers(i,first,states,before,gradients)+[(earlier.PARENT,penultimate),
                                                          (crosspath,crossreceipt),(cost_path,cost_receipt),
                                                          (order_path,order_receipt),(spec_path,spec_receipt),
                                                          (dist_path,dist_receipt),(spectrum_path,spectrum_receipt),
                                                          (parent_folder,parent_receipt),(folder,fit)]
        info,report = audit_fit(i,layers,terms991,issue,sites)
        fits.append(report)
        print('Training replay',i,report,flush=True)
        for site in prior.SITES[2*i:2*i+2]:
            names = {k:doc['sites'][site][k]['winner'] for k in ('previous','marginals1020','orderflow991','marginals1020/no_shape')}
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
    assert sum(a['entries'] for a in reports.values())==140*208507
    output = dict(study=1025,score=pin,lock=LOCK,issue=doc['issue'],code=prior.digest(Path(__file__)),
                  profiles=profiles,fits=fits,sites=reports,decision=doc['decision'])
    print('Verified',prior.write(root/'review.json',output),flush=True)


if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
