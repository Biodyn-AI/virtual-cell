"""1066. Historical common convex bounds and per-cell loss ceilings."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog,minimize
from scripts import division1062_score as s
from scripts import systems_division_renewal as b
from scripts.systems_division_renewal_score import draws

SCORES = '2916b12059cc394274fa93ce43f7a167a922cc3a7a5a7aa2f20f0f1ce5387e81'
REVIEW = 'd3cc8dbee555ebff225d3ad46da3b2b2961719c1d508e01e2c7313abd0ccda11'
ISSUED = {1049:'c92da185879ddf172faf3e417c3c30171acc4c13bfef99827540bbeb7aaf1c61',
          1058:'b53a535fd11b5a43c204365e65df6448ff802ddcde4a92ef11f0f99dc8a9f177',
          1062:'8893158d8176c5c5790adf7b4b8eb2788d834e9286ada40cbebf31cb2e21876f'}
SITES = ('Clemson20','Granada','Clemson10')
MENUS = dict(nominees=[8,17,26],expanded=list(range(27)))


def compulsory(mass):
    return np.flatnonzero(mass>np.ceil((mass.sum()-1)*.003125))


def selector(p,y):
    chosen = np.where(y>0,p.max(1),p.min(1))
    np.testing.assert_equal((chosen-y)**2,((p-y[:,None])**2).min(1))
    return chosen


def optimize(risk):
    """Bracket the best smallest percentage gain over a finite set of requirements."""
    n,k,_ = risk.shape
    def terms(w):
        a = risk@w
        return 100*(1-a@w),-200*a
    def constraints(z):
        return terms(z[:-1])[0]-z[-1]
    def jacobian(z):
        # Remove a common gradient along the simplex normal for conditioning.
        dx = terms(z[:-1])[1]
        return np.c_[dx-dx.mean(1,keepdims=True),-np.ones(n)]
    start = np.ones(k)/k
    trial = minimize(lambda z:-z[-1],np.r_[start,terms(start)[0].min()],
        jac=lambda z:np.r_[np.zeros(k),-1.],method='SLSQP',
        bounds=[(0.,1.)]*k+[(None,None)],options=dict(ftol=1.e-12,maxiter=300),
        constraints=[dict(type='ineq',fun=constraints,jac=jacobian),
                     dict(type='eq',fun=lambda z:z[:-1].sum()-1,jac=lambda z:np.r_[np.ones(k),0.])])
    w = trial.x[:-1].clip(0,1)
    w /= w.sum()
    gain,gradient = terms(w)
    # Each gain is concave. Its tangent at w bounds the entire simplex.
    tangent = gradient+(gain-gradient@w)[:,None]
    lp = linprog(np.r_[np.zeros(n),1.],A_ub=np.c_[tangent.T,-np.ones(k)],b_ub=np.zeros(k),
                 A_eq=np.r_[np.ones(n),0.][None,:],b_eq=[1.],
                 bounds=[(0.,1.)]*n+[(None,None)],method='highs-ds',options={'threads':1})
    assert lp.success
    mix = np.maximum(0.,lp.x[:-1])
    mix /= mix.sum()
    active = np.flatnonzero(mix>0)
    upper = float((mix@tangent).max())
    lower = float(gain.min())
    assert upper>=lower-1.e-8
    return dict(weights=w.tolist(),lower=lower,upper=upper,worst=int(gain.argmin()),
                support=active.tolist(),multipliers=mix[active].tolist(),optimizer=int(trial.status))


def comparison(base,own,panel):
    n = len(panel['counts'])
    return s.contrast('reference',base[0],own[0],base[n+1:],own[n+1:],panel['mass'],
                      base[1:n+1]-own[1:n+1])


def assess(panel,p):
    y = panel['y']
    def reweight(values):
        return panel['w']@(np.bincount(panel['record'],weights=values)/panel['counts'])
    own = reweight((p-y)**2)
    chance = reweight(p*p+panel['rate']*(1-2*p))
    return dict(error=own[0],full=comparison(panel['base'],own,panel),
                including_nominee=comparison(panel['expanded'],own,panel),
                assignment=comparison(chance,own,panel))


def read(site,prior):
    predictions,names = [],[]
    first = None
    for study,pin in ISSUED.items():
        folder = b.BASE/('2026-12-21-division-'+str(study))
        receipt = json.loads(b.checked(folder/'issued.json',pin).read_bytes())
        packet = b.load(b.checked(folder/(site+'.npz'),receipt['sites'][site]['file']))
        if first is None:
            first = packet
        for key in ('key','field','hour','birth'):
            np.testing.assert_equal(packet[key],first[key])
        np.testing.assert_equal(packet['names'],receipt['names'])
        predictions.append(packet['pred'])
        names += receipt['names']
    probs = np.column_stack(predictions)
    y = (s.outcomes(site,first)>0).astype(float)
    assert probs.shape==(len(y),27) and np.isfinite(probs).all()
    assert np.min(probs)>=0 and np.max(probs)<=1
    units,record,count = np.unique(first['field'],return_inverse=True,return_counts=True)
    _,image = np.unique(np.c_[first['field'],first['hour']],axis=0,return_inverse=True)
    rate = (np.bincount(image,weights=y)/np.bincount(image))[image]
    n = len(count)
    sampled,mass = draws(n)
    w = np.vstack([np.ones(n)/n,(1.-np.eye(n))/(n-1),sampled])
    file = site+'_all.npz'
    saved = b.load(b.checked(s.OUT/file,prior['files'][file]))
    np.testing.assert_equal(units,saved['units'])
    assert saved['extras'].shape==(n,222)
    base = np.minimum(saved['base_minima'],(w@saved['extras']).min(1))
    loss = np.bincount(record,weights=(probs[:,-1]-y)**2)/count
    np.testing.assert_allclose(loss,saved['candidate'],rtol=0.,atol=2.e-15)
    expanded = np.minimum(base,w@loss)
    panel = dict(p=probs,names=names,y=y,w=w,counts=count,mass=mass,base=base,
                 expanded=expanded,rate=rate,record=record)
    replay = assess(panel,probs[:,-1])
    for key in ('full','assignment'):
        row = prior['panels'][site]['all']['comparisons'][key]
        for kind in ('absolute','relative'):
            for q in ('95','975','99375'):
                if row[kind] is None:
                    assert replay[key][kind] is None
                else:
                    np.testing.assert_allclose(row[kind][q],replay[key][kind][q],rtol=0.,atol=1.e-9)
        for k in ('gain','pct','omission','brier'):
            np.testing.assert_allclose(row[k],replay[key][k],rtol=0.,atol=1.e-10)
    return panel


def requirements(panels,stage):
    rows = []
    for site in SITES[:2]:
        rows.append((site,0))
    if stage!='points':
        for site in SITES[:2]:
            rows.extend((site,i+1) for i in range(len(panels[site]['counts'])))
    if stage=='necessary':
        rows.extend(('Clemson20',int(i)+7) for i in compulsory(panels['Clemson20']['mass']))
    return rows


def matrices(panels):
    gram = {}
    for site in SITES[:2]:
        a = panels[site]
        residual = a['p']-a['y'][:,None]
        records = []
        for j,n in enumerate(a['counts']):
            x = residual[a['record']==j]
            records.append((x.T@x)/n)
        gram[site] = np.asarray(records)
    return gram


def criterion(panels,gram,stage,ix):
    rows = []
    for site,k in requirements(panels,stage):
        a = panels[site]
        assert a['base'][k]>0
        z = np.tensordot(a['w'][k],gram[site],axes=(0,0))
        rows.append(z[np.ix_(ix,ix)]/a['base'][k])
    return np.stack(rows)


def run():
    assert __debug__
    source = json.loads(b.checked(s.OUT/'scores.json',SCORES).read_bytes())
    review = json.loads(b.checked(s.m.HOME/'verification.json',REVIEW).read_bytes())
    assert review['decisions'] and review['scores']==SCORES and source['issued']==ISSUED[1062]
    panels = {site:read(site,source) for site in SITES}
    gram = matrices(panels)
    names = panels[SITES[0]]['names']
    assert all(a['names']==names for a in panels.values())
    report = dict(study=1066,scores=SCORES,review=REVIEW,issued=ISSUED,menus={})
    for key,ix in MENUS.items():
        menu = dict(names=[names[i] for i in ix])
        for stage in ('points','omissions','necessary','oracle'):
            entry = {} if stage=='oracle' else optimize(criterion(panels,gram,stage,ix))
            entry['panels'] = {}
            for site,a in panels.items():
                values = a['p'][:,ix]
                pred = selector(values,a['y']) if stage=='oracle' else values@entry['weights']
                entry['panels'][site] = assess(a,pred)
            menu[stage] = entry
            print(key,stage,entry.get('lower'),entry.get('upper'),
                  [(p['full']['pct'],p['full']['absolute']['99375'][0]) for p in entry['panels'].values()])
        report['menus'][key] = menu
    print(s.m.old.save(Path('results/division1066.json'),report))


if __name__=='__main__':
    run()
