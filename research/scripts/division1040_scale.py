"""Post hoc only. Bound the gains any rescaling of the saved 1040 correction can achieve."""
import json
import numpy as np
from scipy.special import expit, logit
from scripts import division1040 as m
from scripts import division1040_score as assess

SCORES = '4fe5dcad6459388accf18929090f74b5b9f95489365264c296888a3555c8532b'
SITES = ['Clemson20','Granada','Clemson10']
GRID = np.linspace(0.,2.,2001)
GROUPS = {'common':[[0,1,2,3]], 'sign':[[0,2],[1,3]], 'birth':[[0,1],[2,3]],
          'birth_sign':[[0],[1],[2],[3]]}


def costs(offset,step,birth,y,field,grid):
    _,index,count = np.unique(field,return_inverse=True,return_counts=True)
    weight = 1./(len(count)*count[index])
    group = 2*birth.astype(int)+(step>0)
    def loss(t):
        values = weight*(expit(offset+t*step)-y)**2
        return np.bincount(group,weights=values,minlength=4)
    # |Brier''(logit)| <= 2*(1/4)^2 + 2*(1/4). Linear interpolation
    # per interval errs by at most max|f''| times squared spacing over 8.
    bound = (5./8)*np.dot(weight,step**2)*(np.diff(grid).max()**2/8.)
    return np.array([loss(t) for t in grid]).T,bound


def limits(curves,error,grid):
    # For ANY weight, the worse gain is bounded by the weighted mean.
    # Maximize that linear combination separately in each disjoint group.
    indices = np.arange(curves.shape[1])
    local = curves.argmax(2)
    def gains(ix):
        return curves[:,indices,ix].sum(1)
    left,right,upper,best = 0.,1.,np.inf,-np.inf
    chosen = None
    for _ in range(50):
        w = (left+right)/2
        blend = w*curves[0]+(1.-w)*curves[1]
        point = blend.argmax(1)
        u = blend.max(1).sum()+w*error[0]+(1.-w)*error[1]
        if u<upper:
            upper,weight = u,w
        values = gains(point)
        if min(values[:2])>best:
            chosen,best = point,min(values[:2])
        if values[0]+error[0]<values[1]+error[1]:
            left = w
        else:
            right = w
    # Improve a feasible lower bound even if tied maxima are far apart.
    for j in indices:
        base = gains(chosen)[:2]-curves[:2,j,chosen[j]]
        chosen[j] = (base[:,None]+curves[:2,j]).min(0).argmax()
    achieved = gains(chosen)
    assert min(achieved[:2]) <= upper+1e-10
    return dict(scales=grid[chosen].tolist(),gains=achieved.tolist(),worst=min(achieved[:2]),
                upper=upper,weight=weight,local_upper=(curves.max(2).sum(1)+error).tolist(),
                local_scales=grid[local].tolist(),local_gains=[gains(row).tolist() for row in local])


def panel(site,issued,anchor,panel_score):
    b = m.b
    packet = b.load(b.checked(m.HOME/(site+'.npz'),issued['sites'][site]['file']))
    start = b.load(b.checked(m.PATHS/(site+'.npz'),anchor['sites'][site]['file']))
    for k in ('field','birth','hour','key'):
        np.testing.assert_equal(packet[k],start[k])
    y = (assess.outcomes(site,packet)>0).astype(float)
    p0 = start['pred'][:,list(start['names']).index('paths_anchor')]
    p1 = packet['pred'][:,list(packet['names']).index('transition1040_full')]
    offset = logit(np.clip(p0,1e-5,.99999))
    step = logit(p1)-offset
    np.testing.assert_allclose(expit(offset+.35*step),packet['pred'][:,-1],atol=1.e-14,rtol=0.)
    loss,error = costs(offset,step,packet['birth'],y,packet['field'],GRID)
    expected = panel_score['comparisons']['transition1040_full']['brier']
    np.testing.assert_allclose(loss.sum(0)[[350,1000]],[panel_score['nominee'],expected],
                               rtol=0.,atol=1e-13)
    return loss,error


def run():
    b = m.b
    scores = json.loads(b.checked(assess.OUT/'scores.json',SCORES).read_bytes())
    issued = json.loads(b.checked(m.HOME/'issued.json',scores['issued']).read_bytes())
    anchor = json.loads(b.checked(m.PATHS/'issued.json',m.ANCHOR).read_bytes())
    checks = [scores['panels'][s]['all'] for s in SITES]
    rows = [panel(s,issued,anchor,c) for s,c in zip(SITES,checks,strict=True)]
    loss,error = map(np.array,zip(*rows))
    report = dict(post_hoc=True,scores=SCORES,sites=SITES,unit_order=['unseen_lower','unseen_raise',
                  'witnessed_lower','witnessed_raise'],groups=GROUPS,grid=[0,2,.001])
    for key in ('full','history1036'):
        baseline = np.array([c['comparisons'][key]['brier'] for c in checks])
        comparisons = dict(reference=baseline.tolist(),tolerance=(100*error/baseline).tolist())
        comparisons['fixed'] = {str(GRID[k]):(100*(1-loss[:,:,k].sum(1)/baseline)).tolist()
                                for k in (0,350,1000,2000)}
        for name,groups in GROUPS.items():
            costs_by_group = np.stack([loss[:,g].sum(1) for g in groups],axis=1)
            curves = 100*(1/len(groups)-costs_by_group/baseline[:,None,None])
            comparisons[name] = limits(curves,100*error/baseline,GRID)
        report[key] = comparisons
    print(m.save(m.HOME/'diagnostic/scale.json',report))


if __name__=='__main__':
    run()
