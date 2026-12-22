"""Predict historical NCI combination growth using line similarity from other agents."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ARMS = ('analog_none', 'analog_uniform', 'analog_rotated', 'analog_mono',
        'analog_growth', 'analog_residual', 'analog_norun', 'analog_nohistory',
        'analog_direct', 'analog_tree', 'analog')
MONO = ['a0', 'a1', 'a2', 'b0', 'b1', 'b2']


def check(history, query):
    """Allow repeated conditions within an archive but never across its boundary."""
    if 'response' in query or not np.isfinite(history.response).all():
        raise ValueError('Require historical responses and a label-free query')
    for frame in (history, query):
        if (not len(frame) or not frame.center.is_unique
                or not np.isfinite(frame[MONO + ['dose_a', 'dose_b']]).all().all()):
            raise ValueError('Incomplete measurements or repeated well identifier')
        if frame.pair.tolist() != ['/'.join(sorted((x,y))) for x,y in zip(frame['first'],frame.second)]:
            raise ValueError('Use canonical unordered pair labels')
    for keys in (['center'], ['line','pair'], ['experiment','plate']):
        support = pd.MultiIndex.from_frame(history[keys])
        if pd.MultiIndex.from_frame(query[keys]).isin(support).any():
            raise ValueError('Shared receiving condition or plate')
    if not set(query.line) <= set(history.line):
        raise ValueError('Unknown cell line')


def nci(a, b):
    return np.where((a < 0) | (b < 0), np.minimum(a,b),
                    np.minimum(a,100.)*np.minimum(b,100.)/100.)


class Kernel:
    """Subtract focal-agent outer products before normalizing the line Gram matrix."""
    def __init__(self, x, column_drugs):
        self.x = x
        self.all = x @ x.T
        members = {}
        self.overlap = {}
        for j, drugs in enumerate(column_drugs):
            for d in set(drugs):
                members.setdefault(d, []).append(j)
            if len(drugs) == 2:
                self.overlap.setdefault(tuple(sorted(drugs)), []).append(j)
        self.by_drug = {d:x[:,js] @ x[:,js].T for d,js in members.items()}

    def gram(self, first, second):
        a,b = sorted((first,second))
        block = self.all - self.by_drug.get(a, 0.)
        if a != b:
            block -= self.by_drug.get(b, 0.)
            common = self.overlap.get((a,b))
            if common:
                z = self.x[:,common]
                block += z @ z.T
        # A zero-norm fingerprint carries no information. Remove cancellation noise.
        empty = block.diagonal() < 1.e-10
        block[empty,:] = 0.
        block[:,empty] = 0.
        norm = np.sqrt(np.where(empty, 1., block.diagonal()))
        return block / np.outer(norm,norm)


def profile(matrix, column_drugs):
    centered = matrix - matrix.median()
    spread = np.maximum(5., np.sqrt((centered**2).mean()))
    x = (centered / spread).clip(-3.,3.).fillna(0.).to_numpy()
    return Kernel(x, column_drugs)


def singles(frame):
    """Collapse all appearances of one cell/drug exposure in the combination panels."""
    columns = ['line','experiment','drug','dose','lot','single']
    return pd.concat([frame[['line','experiment',name,'dose_'+side,'lot_'+side,side+'1']]
                      .set_axis(columns,axis=1) for side,name in [('a','first'),('b','second')]],
                     ignore_index=True)


def other_singles(history, query, lines):
    x = singles(history)
    exposures = ['line','drug','dose','lot','experiment']
    source = x.groupby(exposures, as_index=False, sort=False).single.median()
    matrix = source.groupby(['line','drug','dose']).single.median().unstack(['drug','dose']).reindex(lines)
    kernel = profile(matrix, [(drug,) for drug,_ in matrix.columns])
    # Use one median per distinct experiment, never the current experiment.
    lookup = {k:(g.experiment.to_numpy(),g.single.to_numpy()) for k,g in
              source.groupby(exposures[:-1],sort=False)}
    rows = singles(query)
    values = {}
    for key in rows[exposures].drop_duplicates().itertuples(index=False,name=None):
        if key[:-1] in lookup:
            experiments, readings = lookup[key[:-1]]
            eligible = readings[experiments != key[-1]]
            if len(eligible):
                values[key] = np.median(eligible)
    offset = np.zeros(len(rows))
    for j,key in enumerate(rows[exposures].itertuples(index=False,name=None)):
        if key in values:
            offset[j] = values[key] - rows.single.iat[j]
    return kernel, offset.reshape(2,-1).T


def canonical(frame):
    reverse = frame['first'].to_numpy() > frame['second'].to_numpy()
    z = frame[['pair','line','experiment']].reset_index(drop=True).copy()
    for key in ('dose','lot'):
        a,b = frame[key+'_a'].to_numpy(),frame[key+'_b'].to_numpy()
        z[key+'0'] = np.where(reverse,b,a)
        z[key+'1'] = np.where(reverse,a,b)
    return z


def features(history, query):
    """Return conditional peer statistics in query order. Data frames use string keys."""
    check(history, query)
    lines = sorted(history.line.unique())
    line_id = {v:i for i,v in enumerate(lines)}
    single, changes = other_singles(history, query, lines)
    h, q = canonical(history), canonical(query)
    measures = ['growth','residual']
    h['growth'] = history.response.to_numpy()
    h['residual'] = h.growth - nci(history.a1.to_numpy(),history.b1.to_numpy())
    profiles = h.groupby(['line','pair'])[measures].median().unstack('pair').reindex(lines)
    kernels = [single]+[profile(profiles[k],[s.split('/') for s in profiles[k].columns]) for k in measures]
    peers = np.zeros((len(q),7))
    offsets = np.zeros((len(q),5,2))
    match = ['pair','dose0','dose1']
    roster = h.groupby(match,sort=False).indices
    for key,idx in q.groupby(match+['lot0','lot1'],sort=False).indices.items():
        donors = roster.get(key[:3])
        if donors is None:
            continue
        pool = h.iloc[donors]
        same = (pool.lot0 == key[3]) & (pool.lot1 == key[4])
        if same.any():
            pool = pool.loc[same]
        group = pool.groupby('line')[measures].median()
        line_index = np.array([line_id[s] for s in group.index])
        query_index = np.array([line_id[s] for s in q.line.iloc[idx]])
        y = group.to_numpy()
        medians = np.median(y,axis=0)
        dif = np.clip(y-medians,-60.,60.)
        peers[idx,:5] = np.r_[medians,np.median(abs(dif),axis=0),len(group)]
        for exp,where in q.iloc[idx].groupby('experiment',sort=False).groups.items():
            same_exp = pool.loc[pool.experiment==exp].groupby('line')[measures].median()
            n = len(same_exp)
            if n:
                peers[where,5:] = (np.median(same_exp.to_numpy(),axis=0)-medians)*n/(n+5.)
        parts = [kernel.gram(*key[0].split('/')) for kernel in kernels]
        for j,k in enumerate([sum(parts)/3.,*parts], start=0):
            coef = np.linalg.solve(k[np.ix_(line_index,line_index)]+np.eye(len(group)),dif)
            pred = k[:,line_index] @ coef
            offsets[idx,0 if j==0 else j+1] = pred[query_index]
            if j == 0:
                offsets[idx,1] = pred[(query_index+1) % len(lines)]
    return dict(peer=peers,kernel=offsets,history=changes)


def design(mono, bank, info, mode='analog'):
    """Calibrate departures from the study 345 reference symmetrically in both drugs."""
    if mode not in ARMS or mono.shape != (len(mono),2,3) or not np.isfinite(mono).all():
        raise ValueError('Require a known arm and six complete single-drug readings')
    mid = mono[:,:,1]
    high = mid.max(1)
    role = (mid==high[:,None]).astype(float)
    role /= role.sum(1,keepdims=True)
    gate = ((high-110.)/20.).clip(0.,1.)
    neural = (bank['neural_direct']+bank['neural_nci'])/2.
    start = bank['common_stack']+gate*(neural-bank['common_stack'])
    if mode=='analog_direct':
        start = bank['neural_direct']
    terms = [bank['neural_direct']-bank['neural_nci'],
             bank['mean_neural']-bank['mean_boosting'],start-bank['nci']]
    single = [(mid-100.).clip(min=0.),mid-.5*(mono[:,:,0]+mono[:,:,2])]
    if mode not in ('analog_none','analog_nohistory'):
        single.append(info['history'])
    for v in single:
        terms.extend([(weights*v).sum(1) for weights in (role,1.-role)])
    if mode!='analog_none':
        g,r,dg,dr,n,run_g,run_r = info['peer'].T
        terms.extend([np.where(n>0,g-start,0.),np.where(n>0,r+bank['nci']-start,0.),
                      dg,dr,n])
        if mode!='analog_norun':
            terms.extend([run_g,run_r])
        if mode!='analog_uniform':
            key = {'analog_rotated':1,'analog_mono':2,'analog_growth':3,'analog_residual':4}.get(mode,0)
            terms.extend(info['kernel'][:,key,:].T)
    block = np.column_stack((np.ones(len(mid)),(np.column_stack(terms)/10.).clip(-5.,5.)))
    x = np.column_stack((block, block*gate[:,None], block*(mid.min(1)/100.).clip(0.,1.)[:,None]))
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite calibration features')
    return start,x


def weights(pairs):
    _,index,n = np.unique(pairs,return_inverse=True,return_counts=True)
    return 1./(len(n)*n[index])


def fit(x, y, w):
    """Solve the regularized smooth absolute loss and check the reweighted normal equations."""
    if (x.ndim!=2 or len(x)!=len(y) or y.shape!=w.shape or y.ndim!=1
            or not np.isclose(w.sum(),1.) or w.min()<0.
            or not all(np.isfinite(v).all() for v in (x,y,w))):
        raise ValueError('Require complete calibration and normalized weights')
    def objective(b):
        err = x@b-y
        scale = np.hypot(4.,err)
        return w@(scale-4.)+.0025*(b@b), x.T@(w*err/scale)+.005*b
    def hessian(b):
        return (x.T*(w*16./np.hypot(4.,x@b-y)**3))@x+.005*np.eye(x.shape[1])
    fit = minimize(objective,np.zeros(x.shape[1]),jac=True,hess=hessian,
                   method='trust-exact',options={'gtol':1.e-10})
    cross = x.T*(w/np.hypot(4.,x@fit.x-y))
    alt = np.linalg.solve(cross@x+.005*np.eye(x.shape[1]),cross@y)
    gap = float(np.max(abs(fit.x-alt)))
    if gap>1.e-6 or np.max(abs(fit.jac))>1.e-7:
        raise ArithmeticError('Calibration did not converge')
    return fit.x,gap
