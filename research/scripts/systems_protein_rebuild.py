"""Nested calibration and marker-level minimax blending. No file or label readers."""
import numpy as np
from scripts import repeat_five_conditional as conditional
from scripts import repeat_five_diversity as diversity
from scripts import repeat_five_ordinal_fit as ordinal
from scripts import systems_protein_ceiling as ceiling
from scripts import systems_protein_regret as regret
from scripts import systems_protein_regret_fit as learner
from scripts import systems_protein_transport as transport
from scripts.repeat_percentile_projection import project

# The authorized source-only and cohort-local columns in the earlier signed order.
DIRECT = np.r_[0:26,33:48,55:69,79:81,86:90,97:99,112:114,122,131,139:141,155:162,
               168:175,182:189,196:207,216:225,236:243,250:258,274:276,
               np.concatenate([np.arange(i,i+4) for i in range(282,338,8)]),354,355,362]
EXTRA = np.r_[225:236,326:330,338:346,363:371]
DIVERSITY = [285,290,291,293,298,299,301,306,309,314,315,316,317,322,323,325,330,331,332,333]
NEW = np.r_[158:184]
ADDITIONS = ('rebuild_marker','rebuild_shared','rebuild_without855')


def roster(labels):
    names = [labels[i] for i in np.r_[DIRECT,371:397,EXTRA]]
    if (len(labels)!=397 or len(set(names))!=215 or tuple(names[158:184])!=regret.METHODS
            or tuple(names[184:195])!=conditional.METHODS[9:]
            or tuple(labels[i] for i in DIVERSITY)!=diversity.SOURCES
            or tuple(names[199:207])!=diversity.METHODS or tuple(names[207:])!=transport.METHODS[1:]):
        raise ValueError('Historical method order mismatch')
    return names


def eligible(pair, inner=None):
    if pair not in regret.PAIRS:
        raise ValueError('Unexpected pair')
    training = [k for p in regret.PAIRS if p!=pair for k in p]
    if inner is not None and inner not in training:
        raise ValueError('Inner site cannot be an outer site')
    return [k for k in training if k!=inner]


def refit_reference(stats):
    """Reuse the 855 objective and controls at three or four source cohorts."""
    if len(stats) not in (3,4):
        raise ValueError('Wrong number of training sites')
    matrix = np.stack([s[0] for s in stats.values()])
    best = np.stack([learner.oracle(s[2]) for s in stats.values()]).mean(1)
    w = np.zeros((8,6,80))
    for j in (0,1,2,3,7):
        ids = learner.ACTIVE[j]
        cols = np.r_[ids,80]
        fit,_ = learner.minimax(matrix[:,:,cols,:][:,:,:,cols],best,learner.PENALTY[ids],j!=0,j==1)
        w[j][:,ids] = fit
    w[4] = w[6] = w[7]
    return w


def indices(raw):
    pos = np.searchsorted(DIRECT,raw)
    if not np.array_equal(DIRECT[pos],raw):
        raise ValueError('Forbidden direct input')
    return pos


def features(x,p):
    base = x[:,:,:127]
    schedule = ordinal.features(base,p[indices([322,323,324,325])])
    direct = dict(zip(diversity.SOURCES,p[indices(DIVERSITY)],strict=True))
    return x[:,:,:112], schedule, diversity.features(base,direct), x


def fit(training, records):
    """Select the permitted records before doing any fitting."""
    if len(training) not in (3,4) or len(set(training))!=len(training):
        raise ValueError('Invalid training set')
    def part(i):
        return {s:records[s][i] for s in training}
    raw, _ = conditional.fits(part(0))
    schedule, _ = ordinal.fit(part(1),None)
    diverse, _ = diversity.fit(part(2),None)
    moved, _ = transport.fit(part(3),None)
    return (np.stack([raw[k] for k in conditional.METHODS[9:]]),schedule,diverse,
            moved[1:],refit_reference(part(4)))


def predict(p, designs, coefficients, stats, history, z):
    c,s,d,t,r = coefficients
    projected = []
    for x,w in zip(designs,(c,s,d,t),strict=True):
        raw = .5 + (np.einsum('nmd,kd->knm',x,w) if w.ndim==2
                   else np.einsum('nmd,kmd->knm',x,w))
        projected.extend(project(q) for q in raw)
    local = learner.personalize(r,stats)
    corrected = history[3] + np.einsum('nmd,kmd->knm',z,local)
    bank = np.concatenate((p,history,np.stack([project(k) for k in corrected]),np.stack(projected)))
    if bank.shape!=(215,len(z),6) or not 0<=bank.min()<=bank.max()<=1:
        raise ValueError('Incorrect 215-method query panel')
    return bank


def gram(p,y):
    diff = np.ascontiguousarray((p-y).transpose(2,0,1))
    return diff @ diff.transpose(0,2,1) / len(y)


def denominator(g):
    """The best of 215 singles and every quartile pair on this training cohort."""
    mean = g.mean(0)
    d = mean.diagonal()
    i,j = np.triu_indices(len(d),1)
    best = d.min()
    for a in (.25,.5,.75):
        v = a*a*d[i] + (1-a)**2*d[j] + 2*a*(1-a)*mean[i,j]
        best = min(best,v.min())
    return float(best)


def blend(g,remove=NEW):
    if len(g)!=4:
        raise ValueError('Require exactly four out-of-cohort error tables')
    baseline = np.array([denominator(v) for v in g])
    costs = g / baseline[:,None,None,None]
    floor = ceiling.floor(costs)
    ids = np.arange(costs.shape[2])
    weights = np.zeros((3,6,len(ids)))
    proof = []
    for i,keep in enumerate((ids,ids,np.delete(ids,remove))):
        w,dual,lo,hi = ceiling.optimum(costs[:,:,keep,:][:,:,:,keep],i!=1,floor)
        weights[i][:,keep] = w
        proof.append(dict(lower=lo,upper=hi,dual=dual.tolist(),baseline=baseline.tolist()))
    return weights,proof
