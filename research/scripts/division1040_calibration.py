"""Post hoc. How much can changing the base rate or preserving the order accomplish?"""
import json
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import isotonic_regression
from scripts import division1040_scale as d
from scripts import division1040 as m

GRID = np.linspace(-1.,1.,1001)
MATURITY = 'afc1b5e19732ca0eeeb5045bcba993c04d21e9b5ef6b09ebc493e9b3d8dc89d3'
JUMP = '75b3807437686b8c3c805d298be729b52edcbb13fe3d11c56699ba1f2fb37003'
MEMORY = '7661d669c655bc309b50897a5dfe121ab896386689aa7810626afc8541d06ceb'


def pava(p,y,weight):
    x,inv = np.unique(p,return_inverse=True)
    total = np.bincount(inv,weights=weight)
    mean = np.bincount(inv,weights=weight*y)/total
    return x,isotonic_regression(mean,weights=total).x


def monotone(samples,reference):
    def gains(x,z):
        return np.array([100*(1.-np.dot(w,(np.interp(p,x,z)-y)**2)/ref)
                         for (p,y,w),ref in zip(samples,reference,strict=True)])
    local = [gains(*pava(*s)).tolist() for s in samples]
    # The best common monotone map for a weighted sum provides a dual upper
    # bound and a feasible map. Ignore the third panel when choosing it.
    p,y,w = map(np.concatenate,zip(*samples[:2]))
    x,inv = np.unique(p,return_inverse=True)
    n = len(samples[0][0])
    low,high,upper,best = 0.,1.,np.inf,-np.inf
    for _ in range(32):
        a = (low+high)/2
        ratio = np.array([a,1.-a])
        weights = w*np.repeat(ratio/reference[:2],[n,len(w)-n])
        total = np.bincount(inv,weights=weights)
        target = np.bincount(inv,weights=weights*y)/total
        z = isotonic_regression(target,weights=total).x
        values = gains(x,z)
        upper = min(upper,ratio@values[:2])
        if min(values[:2])>best:
            chosen,best = values,min(values[:2])
        if values[0]<values[1]:
            low = a
        else:
            high = a
    assert best<=upper+1e-8
    return dict(local_gains=local,upper=upper,gains=chosen.tolist(),worst=best)


def intercept(samples,reference):
    def losses(p,y,w):
        logits = logit(p)
        return np.array([w@((expit(logits+t)-y)**2) for t in GRID])
    loss = np.stack([losses(*s) for s in samples])
    error = 100*(5/8)*np.diff(GRID).max()**2/8/reference
    return d.limits(100*(1-loss/reference[:,None])[:,None,:],error,GRID)


def panel(site,issued,info):
    b = m.b
    name = site+'.npz'
    packet = b.load(b.checked(m.HOME/name,issued['sites'][site]['file']))
    def column(root,pin,key,manifest=False):
        if manifest:
            digest = b.manifest(root/'SHA256SUMS',pin)[name]
        else:
            receipt = json.loads(b.checked(root/'issued.json',pin).read_bytes())
            digest = receipt['sites'][site]['file']
        source = b.load(b.checked(root/name,digest))
        for k in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[k],source[k])
        return source['pred'][:,list(source['names']).index(key)]
    _,ix,count = np.unique(packet['field'],return_inverse=True,return_counts=True)
    w = 1./(len(count)*count[ix])
    y = (d.assess.outcomes(site,packet)>0).astype(float)
    names = packet['names'].tolist()
    anchor = column(m.PATHS,m.ANCHOR,'paths_anchor')
    control = packet['pred'][:,names.index('transition1040_full')]
    if site=='Granada':
        a = column(b.BASE/'2026-12-19-systems-division-maturity',MATURITY,'maturity_level')
        rival = .5*(a+column(m.PILOT,m.PRIOR,'horizons_shuffled'))
    elif site=='Clemson10':
        a = column(b.BASE/'2026-12-19-systems-division-transitions',JUMP,'jump_state',True)
        rival = .5*(a+column(b.BASE/'2026-12-19-systems-division-memory-score',MEMORY,'memory_direct',True))
    else:
        rival = control
    checks = info['comparisons']
    rows = dict(paths_anchor=anchor,transition1040=packet['pred'][:,-1],transition1040_full=control,full=rival)
    for k,p in rows.items():
        score = info['nominee'] if k=='transition1040' else checks[k]['brier']
        assert abs(w@((p-y)**2)-score)<1e-13
    print(site,'all forecast errors match',flush=True)
    return {k:(p,y,w) for k,p in rows.items()}


def run():
    scores = json.loads(m.b.checked(d.assess.OUT/'scores.json',d.SCORES).read_bytes())
    issued = json.loads(m.b.checked(m.HOME/'issued.json',scores['issued']).read_bytes())
    checks = [scores['panels'][s]['all'] for s in d.SITES]
    refs = np.array([c['comparisons']['full']['brier'] for c in checks])
    panels = [panel(s,issued,c) for s,c in zip(d.SITES,checks,strict=True)]
    report = dict(post_hoc=True,scores=d.SCORES,sites=d.SITES,grid=[-1,1,.002],reference=refs.tolist())
    for name in panels[0]:
        rows = [s[name] for s in panels]
        report[name] = dict(intercept=intercept(rows,refs),monotone=monotone(rows,refs))
        print(name,report[name]['intercept']['upper'],report[name]['monotone']['upper'],flush=True)
    print(m.save(m.HOME/'diagnostic/calibration.json',report))


if __name__=='__main__':
    run()
