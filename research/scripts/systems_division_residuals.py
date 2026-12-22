"""996. Learn corrections for image means and within-image deviations separately."""
import json
from pathlib import Path
import sys
import numpy as np

from scripts import systems_division_environment as parent
from scripts import systems_division_renewal as b
from scripts.systems_division_history import save
from scripts.repeat_live_observation import images

HOME = b.BASE/'2026-12-19-systems-division-residuals'
PLAN = 'e660250207c2856db71a158ce9f67df3320ba98190d7781d8525114684659345'
PRIOR = '40f8a36ae857f9803b06893224c000e512870b7b2a6703003142a570dd4e5e0d'
SCORES = 'f52f5f4a8555f03ff60dd857c70d3ccaa1e6dc3ffa74d99c78ea866292fed495'
MODES = ('together','pooled','level','cell','rotate','early','late','full','reverse','omit','joint')
NAMES = tuple('residuals_'+key for key in MODES)


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_residuals_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = json.loads(b.checked(parent.HOME/'issued.json',PRIOR).read_text())
    network = parent.freeze(old['lock'])
    return old,network


def decompose(x,f,h):
    means = np.empty_like(x,dtype=float)
    for ix in images(f,h):
        means[ix] = x[ix].mean(0)
    return means,x-means


def agree(a,c):
    return np.where(a*c>0,np.sign(a)*np.minimum(abs(a),abs(c)),0.)


def learn(x,y,f):
    _,idx,count = np.unique(f,return_inverse=True,return_counts=True)
    wt = (len(f)/len(count))/count[idx]
    return np.linalg.solve((x.T*wt)@x+np.eye(x.shape[1]),x.T@(y*wt))


def inputs(site,receipts):
    environment,network = receipts
    name = site+'.npz'
    cached = site+'_network.npz'
    archive = parent.parent
    env = b.load(b.checked(parent.HOME/name,environment['sites'][site]['file']))
    pop = b.load(b.checked(archive.HOME/cached,network['files'][cached]))
    earlier = archive.old
    previous = json.loads(b.checked(earlier.network.HOME/'issued.json',earlier.ISSUE).read_text())
    recurrent = b.load(b.checked(earlier.network.HOME/name,previous['files'][name]))
    p,_,f,h,y,_ = earlier.parent.inputs(site)
    n = len(y)
    for k,j in [('field',f),('hour',h),('key',pop['key'])]:
        np.testing.assert_equal(pop[k],j)
        np.testing.assert_equal(recurrent[k],j)
        np.testing.assert_equal(env[k],j[n:])
    assert h[n:].min()==48 and h[:n].max()==46 and np.array_equal(np.unique(h),np.arange(24,72,2))
    def split(block):
        return block[:,:,2:].mean(0,dtype=float).sum(1)
    columns = [*pop['prob'],env['replacement'],recurrent['prob'][0]]
    x = np.column_stack([split(v) for v in columns])-p[:,None]
    baseline = env['pred'][:,env['names'].tolist().index('environment_anchor')]
    return env,x,y-p[:n],f,h,baseline


def fit(x,y,f,h,a):
    n = len(y)
    assert len(x)==n+len(a) and h[:n].max()+2<=h[n:].min()
    low,high = decompose(x,f,h)
    count,local = decompose(y,f[:n],h[:n])
    fits = {}
    def pieces(tag,z,r):
        predicted = {}
        for period,mask in [('early',h[:n]<36),('late',h[:n]>=36),('pooled',np.ones(n,bool))]:
            beta = learn(z[:n][mask],r[mask],f[:n][mask])
            predicted[period] = z[n:]@beta
            fits[tag+'_'+period] = beta.tolist()
        predicted['stable'] = agree(predicted['early'],predicted['late'])
        return predicted
    level,cell = pieces('level',low,count),pieces('cell',high,local)
    total = level['stable']+cell['stable']
    shuffled = cell['stable'].copy()
    for ix in images(f[n:],h[n:]):
        shuffled[ix] = cell['stable'][np.roll(ix,1)]
    delta = {k:level[k]+cell[k] for k in ('early','late','pooled')}
    delta.update(together=pieces('together',x,y)['stable'],level=level['stable'],cell=cell['stable'],
                 rotate=level['stable']+shuffled,full=total,reverse=-total,joint=total,
                 omit=pieces('omit_level',low[:,1:],count)['stable']+pieces('omit_cell',high[:,1:],local)['stable'])
    limit = .5*np.minimum(a,1.-a)
    pred = np.column_stack([a+(1. if key=='full' else .5)*delta[key].clip(-limit,limit) for key in MODES])
    assert np.isfinite(pred).all() and pred.min()>=0 and pred.max()<=1
    return pred,fits


def issue(pin):
    receipts = freeze(pin)
    files = {}
    for site in b.SITES:
        env,x,y,f,h,a = inputs(site,receipts)
        pred,coef = fit(x,y,f,h,a)
        name = site+'.npz'
        packet = {k:env[k] for k in ('field','hour','key','birth')}
        assert len(a)==b.SITES[site][0]
        stamp = parent.parent.memory.store_npz(HOME/name,names=NAMES,pred=pred,**packet)
        files[site] = dict(file=stamp,coef=coef,pilot=len(y),queries=len(a))
        print(site,len(y),len(a),flush=True)
    freeze(pin)
    for site,entry in files.items():
        b.checked(HOME/(site+'.npz'),entry['file'])
    note = dict(study=996,sites=files,names=NAMES,lock=pin,prior=PRIOR,plan=PLAN)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
