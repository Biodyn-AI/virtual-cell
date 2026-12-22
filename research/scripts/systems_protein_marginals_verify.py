"""Independent 1020 reconstruction of rank curves, correction fits and comparisons."""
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
PARENT = prior.BASE/'2026-12-19-systems-protein-spectrum'
PREVIOUS = '449ced47a54f7623f1b6dbb2ebd29e96d7d794321f47b0bedf8d9253a9e36dbd'
LOCK = 'f5d2e411d8d300e033f3ff5b8add7cece85da70b05776d3194c68fce16808977'
NETWORK = 'f3023c686b3c37bb3063c41ad9eee6eee41ec275dc55abdd753684d6b7844028'
NEURAL_PIN = 'b118940a81c0ec2d1c0078c9177d03a63bb347519ff76e5d7faa568d6bbe41ab'
PLAN = '3e7d96c7d1d221af1a0a93a138df3c9b39831dbac6cb36cfd8465b8a21a8338d'
spectral = prior.load_module(prior.REPO/'scripts/systems_protein_spectrum_verify.py',
                             'd7208de05630783d9c8817d65b115703539ddf2013ce4e3aed4920b2b598e477')
distilled = spectral.distilled
original_review = distilled.original_review
previous_review = original_review.previous_review
last_review,earlier = previous_review.last_review,previous_review.earlier
g,s,v,old = earlier.g,earlier.s,earlier.v,earlier.old
MODES = ['balanced','no_balance','no_pinball','midpoint']
NAMES = (['marginals1020']+['marginals1020/'+k for k in MODES[1:]+['no_shape','axis']]
         +['marginals1020/direct_'+k for k in MODES])
REQUIRED = ['full','previous','orderflow991','spectrum1013',*NAMES[1:6]]


def integrate(knots):
    """Independently sum truncated powers. No finite differences of cumulative areas."""
    n = len(knots)
    axis = knots.transpose(1,0,2)
    positions = np.pad(axis,((0,0),(0,0),(1,1)))
    positions[:,:,-1] = 1.
    rates = 1/(8*n*np.diff(positions))
    jumps = np.diff(np.pad(rates,((0,0),(0,0),(1,1)))).reshape(6,-1)
    z = positions.reshape(6,-1)
    indices = z.argsort(axis=1)
    ordered = np.take_along_axis(z,indices,1)
    signed = np.take_along_axis(jumps,indices,1)
    # Each jump at y adds d*(t-y)+ to F(t) and d*(t-y)+²/2 to its primitive.
    d0 = np.cumsum(signed,axis=1)
    d1 = np.cumsum(signed*ordered,axis=1)
    d2 = np.cumsum(signed*ordered**2,axis=1)
    def restore(values):
        raw = np.empty_like(values)
        np.put_along_axis(raw,indices,values,axis=1)
        return raw.reshape(positions.shape)
    f = restore(d0*ordered-d1)
    a = restore(.5*((d0*ordered-2*d1)*ordered+d2))
    average = (np.diff(a)/np.diff(positions)).mean(-1).T
    return average,f[:,:,1:-1].transpose(1,0,2)


def forward(x,y,w,mode):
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
    z = [a-a[:128].mean(0) for a in basis]
    initial = [layer(a,'initial') for a in hidden]
    rank = (rankdata(y,axis=1)-64.5)/128
    error = rank-np.stack([a[:128] for a in initial])
    wave = np.exp(1j*(rank@directions))
    responses = np.concatenate((error,abs(error),y>0,wave.imag,wave.real),axis=2)
    means = responses.mean(1)
    slopes = old.joint(np.stack([a[:128] for a in z]),responses-means[:,None,:])
    forecasts,knots = [],[]
    for h,b,f,c,m in zip(hidden,initial,z,slopes,means,strict=True):
        delta = f[128:]@c
        u = np.column_stack((h[128:],delta,np.broadcast_to(m,delta.shape)))
        logits = layer(activation(u,'decode.0'),'shape').reshape(-1,6,8)
        direction = np.arange(7,-8,-2)/16
        logits += (b[128:]+delta[:,:6])[:,:,None]*direction/np.mean(direction**2)
        positive = np.exp(logits-logits.max(axis=-1,keepdims=True))
        curve = np.cumsum(.00625+.95*positive/positive.sum(axis=-1,keepdims=True),axis=-1)[:,:,:-1]
        if mode=='no_balance':
            p = (curve.sum(2)+.5)/8
            p = p-p.mean(0)+.5
        else:
            p,curve = integrate(curve)
        forecasts.append(old.project(p))
        knots.append(curve)
    return np.vstack(forecasts),np.vstack(knots)


def check_profiles(root,sites,note):
    assert note['study']==1020 and note['names']==MODES and note['sites']==list(sites)
    assert note['lock']==NETWORK and note['plan']==PLAN and note['steps']==3200
    assert note['training']=='7365bdab06031e7496b0be91942a06f2a8f397f1716ef2819047aec8bbcd8d82'
    fits = {}
    for seed,sha in zip((5013,6013),note['fits'],strict=True):
        fit = prior.read(check(root/f'fit{seed}.json',sha))
        assert fit['training']==note['training'] and fit['seed']==seed and fit['lock']==NETWORK
        assert fit['plan']==PLAN and fit['steps']==3200
        for mode in MODES:
            name = f'weights{seed}_{mode}.npz'
            with np.load(check(root/name,fit['files'][name])) as f:
                trace = f['trace']
                assert trace.shape==(3200,3) and np.isfinite(trace).all() and (trace[:,:2]>0).all()
                assert np.all(trace[:,2]>0) if mode!='no_pinball' else np.all(trace[:,2]==0)
                fits[seed,mode] = {k:f[k].astype(float) for k in f.files if k!='trace'}
    profiles,report = {},{}
    for site,people in sites.items():
        x,y,ids,ends = old.cohort(people)
        file = site+'.npz'
        with np.load(check(root/'profiles'/file,note['files'][file])) as f:
            assert f['names'].tolist()==MODES
            np.testing.assert_array_equal(ids,f['ids'])
            np.testing.assert_array_equal(ends,f['ends'])
            direct,knots = f['pred'],f['knots']
        gaps = []
        shapes = []
        for seed,outputs in zip((5013,6013),direct,strict=True):
            curves = []
            for mode,p in zip(MODES,outputs,strict=True):
                actual,q = forward(x,y,fits[seed,mode],mode)
                gaps.append(float(np.max(abs(actual-p))))
                curves.append(q)
            shapes.append(curves)
        gap = float(np.max(abs(np.mean(shapes,axis=0)-knots)))
        assert max(gaps)<2.e-5 and gap<3.e-5,(gaps,gap)
        report[site] = dict(gap=max(gaps),curve_gap=gap,entries=direct.size,knots=knots.size)
        axis_note = prior.read(check(PARENT/'profiles/issued.json',spectral.NEURAL_PIN))
        with np.load(check(PARENT/'profiles'/file,axis_note['files'][file])) as f:
            assert f['names'][1]=='axis'
            np.testing.assert_array_equal(ids,f['ids'])
            previous = f['pred'][:,1].mean(0)
        profiles[site] = list(zip(np.split(ids,ends[:-1]),np.split(np.mean(direct,0),ends[:-1],axis=1),
                                  np.split(knots,ends[:-1],axis=1),np.split(previous,ends[:-1]),strict=True))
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
    assert receipt['names']==NAMES and receipt['study']==1020
    assert receipt['axis']==spectral.NEURAL_PIN
    old_folder,saved = layers[-5]
    assert receipt['parent']==prior.digest(old_folder/'issued.json') and saved['allowed']==allowed
    assert saved['pair']==pair and saved['profiles']==prior.digest(original_review.PARENT/'profiles/issued.json')
    with np.load(check(old_folder/'fit.npz',saved['files']['fit.npz'])) as f:
        anchor = f['weights'][0]
        expected = np.einsum('i,nij,j->n',anchor,f['grams'],anchor)
    with np.load(check(folder/'fit.npz',receipt['files']['fit.npz'])) as f:
        weights,gram,alternate = f['weights'],f['grams'],f['independent']
    np.testing.assert_allclose(gram[:,:,0,0],np.tile(expected[:,None],(1,6)),rtol=0.,atol=2.e-13)
    discrepancy = float(abs(gram-alternate).max())
    assert discrepancy<2e-13
    proof = 0.
    for k,beta in enumerate(weights):
        # The alternate products were computed separately by protein during fitting.
        q = sum(m/m[0,0] for m in alternate[:,k])/4
        system = q[1:,1:]+np.eye(35)/500
        assert np.linalg.eigvalsh(system).min()>.001999999
        optimum = np.linalg.lstsq(system,-q[0,1:],rcond=None)[0]
        proof = max(proof,float(abs(optimum-beta).max()))
    assert proof<1.e-10
    return (note,path,prior_bank,weights,anchor),dict(gram_gap=discrepancy,solution_gap=proof)


def correct(weights,a,shift,previous,direct,knots):
    predictions = []
    for k,(w,r) in enumerate(zip(weights,[*direct,direct[0],previous],strict=True)):
        coefficients = w[:5]+w[5:].reshape(6,5)
        update = (r-shift)*coefficients[:,0]+(r-a)*coefficients[:,1]
        if k<4:
            q = knots[k].transpose(2,0,1)
            update += ((q[3]-r)*coefficients[:,2]+(q[1]-r+q[5]-r)*coefficients[:,3]
                       +(r-.5)*(q[6]-q[0]-.75)*coefficients[:,4])
        predictions.append(old.project(a+update-update.mean(0)))
    return np.stack(predictions)


def reconstructed(info,site,roster,examples):
    note,path,archive,weights,anchor = info
    raw = previous_review.records(original_review.PARENT,site,roster,note,path,archive)
    for (name,ids,bank),(matched,direct,knots,axis) in zip(raw,examples,strict=True):
        np.testing.assert_array_equal(ids,matched)
        a = np.einsum('i,ijk->jk',anchor,bank)
        fit = correct(weights,a,bank[285],axis,direct,knots)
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
        v.audit.rank_guard(bank[353:])
        gap = max(gap,float(abs(estimate-bank[353:]).max()))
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
    assert doc['lock']==LOCK and doc['previous']==PREVIOUS and doc['study']==1020
    issue = prior.read(check(root/'issued.json',doc['issue']))
    note = prior.read(check(root/'profiles'/'issued.json',issue['profiles']))
    previous = g.read_scores(PARENT,PREVIOUS)
    assert issue['parent']==previous['issue'] and issue['names']==NAMES and issue['lock']==LOCK
    assert doc['methods']==previous['methods']+NAMES
    last = prior.read(check(PARENT/'issued.json',previous['issue']))
    distillation = g.read_scores(spectral.PARENT,previous['previous'])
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
    settings = g.definitions(doc['methods'],353,NAMES)
    for key in earlier.ROSTER+earlier.NAMES+last_review.NAMES+previous_review.NAMES+original_review.NAMES+distilled.NAMES+spectral.NAMES:
        settings[2][key] = (353,key)
    for k in [*NAMES[7:],'resampling971/shift','spectrum1013/direct_joint','spectrum1013/direct_axis']:
        settings[2]['direct/'+k] = (359,k)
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
        layers = g.layers(i,first,states,before,gradients)+[(earlier.PARENT,penultimate),
                                                          (crosspath,crossreceipt),(cost_path,cost_receipt),
                                                          (order_path,order_receipt),(spec_path,spec_receipt),
                                                          (dist_path,dist_receipt),
                                                          (parent_folder,parent_receipt),(folder,fit)]
        info,report = audit_fit(i,layers,terms991,issue,sites)
        fits.append(report)
        print('Training replay',i,report,flush=True)
        for site in prior.SITES[2*i:2*i+2]:
            names = {k:doc['sites'][site][k]['winner'] for k in ('previous','spectrum1013','orderflow991',NAMES[6])}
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
    assert sum(a['entries'] for a in reports.values())==140*197472
    output = dict(study=1020,score=pin,lock=LOCK,issue=doc['issue'],code=prior.digest(Path(__file__)),
                  profiles=profiles,fits=fits,sites=reports,decision=doc['decision'])
    print('Verified',prior.write(root/'review.json',output),flush=True)


if __name__=='__main__':
    verify(Path(sys.argv[1]),sys.argv[2])
