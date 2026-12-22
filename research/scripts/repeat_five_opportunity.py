"""Diagnostic linear models, strictly separated by receiving laboratory."""
from itertools import combinations
import numpy as np
from scipy.linalg import cho_factor,cho_solve,helmert
from scipy.optimize import isotonic_regression

DIRECT=1.e-5
INTERACTION=3.e-4
METHODS=['global','marker','marker_shrink','person','person_shuffle','marker_person']
IDENTITY=helmert(6).T*np.sqrt(6.)

def mid(y):
    table=np.sort(y)
    return (np.searchsorted(table,y,'left')+np.searchsorted(table,y,'right'))/(2*len(y))

def project(value):
    """Project onto feasible within-person expected ranks, once, after blending."""
    n,m=value.shape
    ranks=(np.arange(n)+.5)/n
    out=np.empty_like(value,dtype=float)
    for j in range(m):
        order=np.argsort(value[:,j],kind='stable')
        z=value[order,j]
        out[order,j]=z-isotonic_regression(z-ranks).x
    assert np.max(abs(out.mean(0)-.5))<1.e-12
    assert np.min(np.cumsum(np.sort(out,axis=0)-ranks[:,None],axis=0))>-1.e-11
    return out

def scalars(x,y,estimates,target):
    """Person summaries depend only on 128 historical reference rows each."""
    direct=estimates[:,0]
    pooled=estimates[:,2:].mean(1)
    def loss(p):
        return ((p-target)**2).mean((1,2))
    tie=np.array([[np.sum((np.unique(count,return_counts=True)[1]/128)**3)
                   for count in person.T] for person in y])
    values=np.column_stack([np.log1p(x.sum(2)).mean(1),tie.mean(1),direct.std(1).mean(1),
                            loss(pooled),loss(direct)-loss(pooled)])
    return np.column_stack([(mid(col)-.5)*np.sqrt(12.) for col in values.T])

def moments(predictions,targets):
    out=[]
    for p,y in zip(predictions,targets,strict=True):
        cells=np.concatenate((p,y[None]),axis=0).transpose(2,0,1)-.5
        out.append(cells@cells.swapaxes(1,2)/len(y))
    return np.stack(out)

def design(h):
    rows=np.ones((len(h),6,11))
    rows[:,:,1:6]=IDENTITY
    rows[:,:,6:]=h[:,None,:]
    return rows

def shuffled(h):
    return h[np.random.default_rng(377).permutation(len(h))]

def assemble(g,z):
    # Every person and marker contributes equally, regardless of query count.
    size=g.shape[-1]-1
    n=len(z)*6
    height=z.shape[-1]
    combine=z.reshape(n,height)
    factors=(combine[:,:,None]*combine[:,None,:]).reshape(n,-1)
    matrix=factors.T@g[:,:,:size,:size].reshape(n,-1)/n
    matrix=matrix.reshape(height,height,size,size).transpose(0,2,1,3).reshape(height*size,-1)
    rhs=(combine.T@g[:,:,:size,-1].reshape(n,-1)/n).ravel()
    return matrix,rhs

def blocks(g,h):
    z=design(h)
    p=design(shuffled(h))[:,:,[0,6,7,8,9,10]]
    return dict(marker=g.mean(0),full=assemble(g,z),negative=assemble(g,p))

def linear(a,b,k):
    matrix=a.copy()
    matrix.flat[::len(b)+1]+=np.r_[np.full(k,DIRECT),np.full(len(b)-k,INTERACTION)]
    solution=cho_solve(cho_factor(matrix,lower=True),b)
    assert np.max(abs(matrix@solution-b))<1.e-12
    return solution.reshape(-1,k)

def outer(panels,held):
    cohort=[values for site,values in panels.items() if site!=held]
    assert held in panels and cohort
    def pool(key,j):
        return np.mean([u[key][j] for u in cohort],axis=0)
    by_marker=np.mean([u['marker'] for u in cohort],axis=0)
    k=by_marker.shape[-1]-1
    a,b=pool('full',0),pool('full',1)
    out={}
    for name,subset in [('global',[0]),('marker_shrink',range(6)),
                        ('person',[0,6,7,8,9,10]),('marker_person',range(11))]:
        idx=(np.array(subset)[:,None]*k+np.arange(k)).ravel()
        out[name]=linear(a[np.ix_(idx,idx)],b[idx],k)
    out['person_shuffle']=linear(pool('negative',0),pool('negative',1),k)
    out['marker']=np.vstack([linear(g[:-1,:-1],g[:-1,-1],k) for g in by_marker])
    # Verify both global and free marker fits directly without any interaction design.
    for name,group in [('global',[by_marker.mean(0)]),('marker',by_marker)]:
        check=np.stack([np.linalg.solve(v[:-1,:-1]+DIRECT*np.eye(k),v[:-1,-1]) for v in group])
        assert np.max(abs(check-out[name]))<1.e-9
    return out

def issue(predictions,h,w):
    """No outcome argument. Each coefficient vector was learned on only the other sites."""
    z=design(h)
    negative=design(shuffled(h))[:,:,[0,6,7,8,9,10]]
    inputs=dict(global_main=z[:,:,:1],marker_shrink=z[:,:,:6],person=z[:,:,[0,6,7,8,9,10]],
                person_shuffle=negative,marker_person=z)
    inputs['global']=inputs.pop('global_main')
    for i,p in enumerate(predictions):
        for name in METHODS:
            weights=w[name] if name=='marker' else inputs[name][i]@w[name]
            forecast=.5+np.einsum('kij,jk->ij',p-.5,weights)
            yield i,name,forecast,project(forecast)

def field_scores(predictions,target,names):
    """The last forecast is a previous nominee, retained outside all pairs."""
    n=len(names)-1
    a,b=np.array(list(combinations(range(n),2))).T
    residual=(predictions-target).transpose(2,0,1)
    gram=residual@residual.swapaxes(1,2)/len(target)
    single=np.diagonal(gram,axis1=1,axis2=2)
    losses=[single[:,:-1]]
    labels=names[:-1].copy()
    for prefix,w in (('',.5),('25:',.25),('75:',.75)):
        losses.append(w*w*single[:,a]+(1-w)**2*single[:,b]+2*w*(1-w)*gram[:,a,b])
        labels.extend(prefix+names[i]+'+'+names[j] for i,j in zip(a,b,strict=True))
    return labels+names[-1:],np.column_stack([*losses,single[:,-1]])

def choose(training,evaluation,mode):
    """Unavailable hindsight only. Optimize the fixed menu under each grouping."""
    axes={'site':(0,1),'marker':(0,),'person':(1,),'both':()}[mode]
    key=np.argmin(training.mean(axis=axes,keepdims=True),axis=2,keepdims=True)
    return float(np.take_along_axis(evaluation,key,axis=2).mean())
