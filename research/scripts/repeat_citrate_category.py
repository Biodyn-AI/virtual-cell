"""One common local paired-contrast rule for the expanded-input historical task."""
import numpy as np
from scripts.repeat_citrate_closure import _quadratic
from scripts.repeat_citrate_condensation import normalized

NOMINEE='paired_role'
ABLATIONS=['pair_complete','pair_half','pair_n_only','pair_unpaired','pair_permuted',
           'pair_no_template','pair_uniform']


def align(source,ids,d):
    order={key:i for i,key in enumerate(source['ids'])}
    if len(order)!=len(source['ids']) or len(set(ids))!=len(ids) or set(ids)-order.keys():
        raise ValueError('Require unique known specimen keys')
    select=[order[key] for key in ids]
    np.testing.assert_array_equal(source['donors'][select],d)
    return source['methods'].tolist(),source['singles'][select]


def contrast(residual,d,k,w):
    """Only training residuals can enter this function."""
    people=sorted(set(d[k])&set(d[~k]))
    per_type=[]
    for group in (k,~k):
        means={who:residual[group&(d==who)].mean(0) for who in np.unique(d[group])}
        per_type.append(means)
    blank=np.zeros(residual.shape[1])
    if len(people)<2:
        return dict(people=len(people),prevalence=float(w@k),paired=blank.tolist(),
                    unpaired=blank.tolist(),strength=0.,variance=0.)
    diffs=np.stack([per_type[0][i]-per_type[1][i] for i in people])
    m=diffs.mean(0)
    variance=diffs.var(0,ddof=1).sum()/len(people)
    energy=m@m
    strength=(len(people)/(len(people)+4.))*energy/(energy+variance) if energy+variance else 0.
    unmatched=[np.mean(list(g.values()),axis=0) for g in per_type]
    return dict(people=len(people),prevalence=float(w@k),paired=m.tolist(),
                unpaired=(unmatched[0]-unmatched[1]).tolist(),
                strength=float(strength),variance=float(variance))


def base_fit(x,d,mass,basis,train,labels,weighted=True):
    """Study 344's closed regression, retaining in-training residuals in this fold."""
    if len(labels)!=train.sum() or not np.isfinite(labels).all():
        raise ValueError('Only the complete training labels may enter regression')
    _,g,n=np.unique(d[train],return_inverse=True,return_counts=True)
    wt=1./(n[g]*len(n))
    z=np.sqrt(x)
    z-=wt@z[train]
    sd=np.sqrt(wt@(z[train]**2))
    design=np.column_stack([np.ones(len(z)),z/np.where(sd>1.e-12,sd,1.)])
    if weighted:
        wt*=mass[train]
        wt/=wt.sum()
    templates=basis.transpose(0,2,1)-1./6.
    targets=np.concatenate([labels[:,:,None]-1./6.,templates[train]],axis=2)
    residual=np.zeros_like(labels)
    for _ in range(1000):
        weights=wt[:,None]/np.hypot(1.,residual/.06)
        coefficients,beta=_quadratic(design[train],targets,weights,True)
        values=1./6.+design@coefficients+templates@beta
        update=values[train]-labels
        if abs(update-residual).max()<1.e-11:
            break
        residual=update
    else:
        raise ArithmeticError('Unpooled regression failed to converge')
    return normalized(np.maximum(values,0.)),wt


def correct(q,role,state,*,strength=None,term='paired'):
    value=state['strength'] if strength is None else strength
    delta=(role-state['prevalence'])[:,None]*value*np.array(state[term])
    return normalized(np.maximum(q+delta,0.))


def permute(d,k):
    rng=np.random.default_rng(384)
    scrambled=k.copy()
    for who in np.unique(d):
        take=d==who
        scrambled[take]=rng.permutation(k[take])
        for _ in range(7):
            rng.permutation(k[take])  # advance over the remaining 384 negative controls
    return scrambled


def paired_fit(x,d,k,mass,basis,held,hidden):
    if (held.dtype!=np.bool_ or held.all() or not held.any() or k.dtype!=np.bool_
            or np.intersect1d(d[held],d[~held]).size):
        raise ValueError('Require separate donors and visible category')
    train=~held
    labels=hidden[train]
    def run(templates=basis,weighted=True,role=k):
        all_fit,w=base_fit(x,d,mass,templates,train,labels,weighted)
        state=contrast(labels-all_fit[train],d[train],role[train],w)
        return all_fit[held],state
    q,state=run()
    n=state['people']
    out=dict(unpooled=q,paired_role=correct(q,k[held],state),
             pair_complete=correct(q,k[held],state,strength=1.),
             pair_half=correct(q,k[held],state,strength=.5),
             pair_n_only=correct(q,k[held],state,strength=n/(n+4.)),
             pair_unpaired=correct(q,k[held],state,term='unpaired'))
    role=permute(d,k)
    shuffled,noise=run(role=role)
    out['pair_permuted']=correct(shuffled,role[held],noise)
    for name,args in [('pair_no_template',dict(templates=basis[:,:0])),('pair_uniform',dict(weighted=False))]:
        prediction,control=run(**args)
        out[name]=correct(prediction,k[held],control)
    return out,state
