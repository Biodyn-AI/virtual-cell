"""Audit the follow-up adjustment and measure the limits of adapting its rows."""
from itertools import combinations
import json
import sys
import numpy as np
from scipy.special import expit
from scripts import division1077_transfer_score as study
from scripts.division1077_transfer_score import m,b,v,t,s

TRANSFER = 'f8045cbb372a748644d35400193e163d1bba3120c5f927e3484533204ed7ae03'


def oracle(p,event,idx,counts):
    chosen = np.where(event,np.max(p,1),np.min(p,1))
    loss = (chosen-event)**2
    np.testing.assert_allclose(loss,((p-event[:,None])**2).min(1),atol=1.e-14)
    return np.bincount(idx,weights=loss)/counts


def contribution(start,new,event,idx,counts):
    gain = (start-event)**2-(new-event)**2
    return (np.bincount(event.astype(int),weights=gain/counts[idx],minlength=2)/len(counts)).tolist()


def marker(x,coef):
    z = x.astype(float)
    values = coef[0]+z@coef[1:15]
    if len(coef)>15:
        quad = np.zeros((14,14))
        quad[np.triu_indices(14)] = coef[15:]
        values += np.sum((z@quad)*z,axis=1)
    return values


def gradients(aux,params):
    errors = []
    x = aux['z'].astype(float)
    for k in ('joint','linear','shuffled'):
        beta = params[k]
        residual = expit(marker(x,beta))-aux['shuffled' if k=='shuffled' else 'y']
        grad = np.r_[residual.sum(),residual@x]
        if len(beta)>15:
            grad = np.r_[grad,((x.T*residual)@x)[np.triu_indices(14)]]
        grad += beta*np.r_[.1,np.full(len(beta)-1,16.)]
        errors.append(float(max(abs(grad))))
    assert max(errors)<1.e-7
    return errors


def verify_forecasts(samples,params):
    errors,site_grads = {},[]
    largest = max(s['n'] for s in samples.values())
    for i,(site,x) in enumerate(samples.items()):
        packet = m.packet(site,t.OUT,study.RELEASE)
        n = x['n']
        source = '2026-12-14-division-live-history/'+site+'/pilot.npz'
        with np.load(b.checked(b.BASE/source,m.last.origin.source(site)[source])) as f:
            raw = f['x']
            pilot = raw[(raw[:,0]%2==0)&(raw[:,0]>=24)]
        birth = np.r_[pilot[:,2],packet['birth']]*2.-1.
        prob = np.r_[expit(x['offset']),x['start']]
        a = 1.-.2/(.1+prob)
        h = np.column_stack((np.vander(a,4,increasing=True),birth,birth*a))
        w = prob*(1.-prob)
        aux = {k:marker(x['z'],params[k]).clip(-8,8)/4 for k in ('joint','shuffled','linear')}
        fitted,grad = [],{}
        for key in ('shuffled','linear','raw','logistic','local','joint'):
            coeff = params[key+'_projection'][i]
            center = aux.get(key,aux['joint'])-h@coeff
            if key=='raw':
                assert not np.any(coeff)
            else:
                assert np.max(abs(h[:n].T@(w[:n]*center[:n])-.1*coeff))<1.e-8
            feat = h[:,[0,1,4]]*center[:,None]
            beta = params[key+'_fit'][i]
            step = w*(feat@beta)
            residual = step[:n]+prob[:n]-x['y']
            if key!='logistic':
                residual *= w[:n]
            grad[key] = (residual@feat[:n])*np.sqrt(largest/n)
            if key=='local':
                assert max(abs(grad[key]+8*beta))<1.e-8
            p = prob[n:]
            clamp = np.minimum(.5*p,.5-.5*p)
            fitted.append(np.clip(step[n:],-clamp,clamp))
        site_grads.append(grad)
        joint = fitted.pop()
        predicted = p[:,None]+.5*np.column_stack([*fitted,-joint,2*joint,np.zeros_like(joint),joint])
        errors[site] = float(np.max(abs(predicted-packet['pred'])))
        assert errors[site]<1.e-11
    for key in t.FITS:
        if key!='local':
            beta = params[key+'_fit']
            np.testing.assert_array_equal(beta[0],beta[1])
            np.testing.assert_array_equal(beta[0],beta[2])
            assert max(abs(sum(g[key] for g in site_grads)+8*beta[0]))<1.e-8
    return errors


def records(site,packet):
    forecasts = []
    for study_id,pin in m.last.BANK.items():
        prior = m.packet(site,b.BASE/f'2026-12-21-division-{study_id}',pin)
        for key in ('hour','field','birth','key'):
            np.testing.assert_equal(prior[key],packet[key])
        forecasts.append(prior['pred'])
    forecasts.extend([m.packet(site,m.last.HOME,m.ISSUED)['pred'],
                      m.packet(site,m.HOME,v.RELEASE)['pred'],packet['pred']])
    return np.column_stack(forecasts)


def assess(site,view,packet,p,lag,receipts):
    file = site+'_'+view+'.npz'
    older,main,ref = receipts
    archives = [b.load(b.checked(root/file,receipt['files'][file]))
                for root,receipt in zip((s.PREV,s.OUT,study.OUT),receipts,strict=True)]
    bank,first,second = archives
    x = packet['pred']
    units,own,chance,loss,rows,idx,count = v.check.records(packet['field'],packet['hour'],lag,x[:,:8],x[:,8],view)
    event = lag[rows]>0
    n = len(units)
    draws,mass = s.score.draws(n)
    w = np.vstack([np.full(n,1./n),(1.-np.eye(n))/(n-1),draws])
    earlier = np.minimum.reduce([bank['base_minima'],(w@bank['extras']).min(1),w@bank['candidate'],
                                 (w@first['controls']).min(1),w@first['trial']])
    additions = w@loss
    full = np.minimum(earlier,additions.min(1))
    groups = dict(full=full,history1077=earlier,controls=additions.min(1),
                  public=(w@bank['base_singles'][:,24:26]).min(1),assignment=w@chance,state1077=w@first['trial'])
    names = t.NAMES[:-1]+['+'.join(pair) for pair in combinations(t.NAMES[:-1],2)]
    groups.update(zip(names,additions.T,strict=True))
    row = ref['panels'][site][view]
    assert set(row['groups'])==set(groups) and set(row['screen'])==set(names)
    candidate = w@own
    gap = max(v.verify_row(row['groups'][k],q,candidate,n,mass) for k,q in groups.items())
    gap = max(gap,max(v.verify_row(row['screen'][k],earlier,q,n,mass)
                      for k,q in zip(names,additions.T,strict=True)))
    assert gap<1.e-9
    np.testing.assert_array_equal(second['comparisons'],list(groups))
    np.testing.assert_allclose(second['omissions'],(np.column_stack(list(groups.values()))-candidate[:,None])[1:n+1],
                               rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(second['screen_omissions'],(earlier[:,None]-additions)[1:n+1],rtol=0.,atol=1.e-12)
    parts = {}
    local = p[rows]
    for key,j in [('state1077',46),('marker1077',55)]:
        parts[key] = contribution(local[:,54],local[:,j],event,idx,count)
        delta = (local[:,54]-event)**2-(local[:,j]-event)**2
        assert abs(sum(parts[key])-np.mean(np.bincount(idx,weights=delta)/count))<1.e-12
    ceilings = {}
    for size in (27,36,47,56):
        err = oracle(local[:,:size],event,idx,count)
        trial = w@err
        gain = full-trial
        limits = s.contrast('expanded',full[0],trial[0],full[n+1:],trial[n+1:],mass,gain[1:n+1])
        ceilings[size] = dict(optimistic_brier=trial[0],nonpositive_draws=int(mass[gain[n+1:]<=0].sum()),
                              impossible_omissions=int((gain[1:n+1]<=0).sum()),**limits)
    print(site,view,[(j,k['nonpositive_draws']) for j,k in ceilings.items()],flush=True)
    return dict(contributions=parts,ceiling=ceilings,transfer_gap=gap)


def run(pin):
    m.freeze('diagnostic',pin)
    m.freeze('transfer',study.LOCK)
    issued = json.loads(b.checked(t.OUT/'issued.json',study.RELEASE).read_bytes())
    main = json.loads(b.checked(s.OUT/'scores.json',v.SCORES).read_bytes())
    later = json.loads(b.checked(study.OUT/'scores.json',TRANSFER).read_bytes())
    _,older = s.authenticate(v.MODEL,v.RELEASE,v.LOCK)
    m.freeze('transfer_score',later['lock'])
    assert later['issued']==study.RELEASE and later['prior']==v.SCORES
    params = b.load(b.checked(t.OUT/'model.npz',issued['model']))
    residuals = gradients(m.auxiliary(),params)
    errors = verify_forecasts(m.load(),params)
    panels = {}
    for site in b.SITES:
        packet = m.packet(site,t.OUT,study.RELEASE)
        p = records(site,packet)
        assert p.shape==(len(packet['pred']),56)
        lag = s.outcomes(site,packet)
        panels[site] = {view:assess(site,view,packet,p,lag,(older,main,later)) for view in ('all','resolved')}
    ok = True
    for site in ('Clemson20','Granada'):
        g = later['panels'][site]['all']['groups']
        ok &= min(g['full']['absolute']['99375'][0],g['full']['omission'][0],g['assignment']['absolute']['975'][0])>0
    assert ok==later['passed']
    output = dict(study=1077,diagnostic=True,lock=pin,source_gradients=residuals,forecast_error=errors,
                  transfer_scores=TRANSFER,panels=panels)
    print(m.old.save(m.HOME/'diagnostic.json',output),flush=True)


if __name__=='__main__':
    run(sys.argv[1])
