"""Simultaneous changes in the areas of tracked nuclei in one image."""
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingClassifier
from scripts.repeat_live_affine import anchor, balanced, fit

METHODS = tuple('exchange_' + name for name in (
    'base', 'focal', 'geometry', 'image', 'rotated', 'isolated', 'overlap',
    'no_closing', 'short', 'long', 'weak', 'strong', 'boost_base', 'boost_full', 'joint'))


def paired(positions, areas):
    """One image in index order. Position and area histories start at the present."""
    n = len(positions)
    if (not n or positions.shape != (n,5,2) or areas.shape != (n,3)
            or not np.isfinite(positions).all() or not np.isfinite(areas).all()
            or np.any(areas <= 0.)):
        raise ValueError('Require five planar positions and three positive areas')
    focal = np.arange(n)[:,None]
    peers = np.arange(n-1)[None,:]
    peers = peers + (peers >= focal)
    distance = cdist(positions[:,0],positions[:,0])[focal,peers]
    weights = 1. / (1. + (distance / 1.5)**4)
    weights /= 1. + weights.sum(1,keepdims=True)
    terms = {k: [] for k in ('geometry','image','rotated','joint','focal')}
    for k,j in ((1,1),(2,4)):
        previous = cdist(positions[:,j],positions[:,j])[focal,peers]
        approach = np.tanh(previous - distance)
        loss = np.maximum(0.,areas[:,k] - areas[:,0])
        growth = np.maximum(0.,areas[:,0] - areas[:,k])[peers]
        overlap = np.minimum(loss[:,None],growth)
        terms['focal'].append(loss)
        for tag,pair in [('joint',overlap),('geometry',loss[:,None]),
                         ('rotated',np.roll(overlap,1,axis=1))]:
            local = pair * weights
            shared = local.sum(1)
            terms[tag].extend((loss-shared,shared,(local*approach).sum(1)))
        shared = overlap.sum(1)/n
        terms['image'].extend((loss-shared,shared,np.zeros(n)))
    values = {k: np.column_stack(v) for k,v in terms.items()}
    if n==1:
        for array in values.values():
            array.fill(0.)
    return values


def features(x,field,ix,xy,disp,scale):
    """No recorded events, future positions, or fields from a second clock are used."""
    n = len(ix)
    if (n==0 or len(np.unique(ix))!=n or x.shape!=(n,30) or field.shape!=(n,)
            or xy.shape!=(n,2) or disp.shape!=(n,5,2) or scale.shape!=(n,)
            or not all(np.isfinite(v).all() for v in (x,field,ix,xy,disp,scale))
            or not np.isin(x[:,0],np.arange(24,48,2)).all()
            or np.any(scale<=0.) or np.any(disp[:,0]!=0.)):
        raise ValueError('Unaligned historical image measurements')
    unit = np.exp(.5*(x[:,15].astype(float)-x[:,13]))
    if (not np.allclose(unit,scale,rtol=0.,atol=1.e-10)
            or not np.allclose(np.linalg.norm(disp[:,4],axis=1),x[:,25],rtol=1.e-6,atol=1.e-6)):
        raise ValueError('Inconsistent scale or displacement')
    order = np.lexsort((ix,x[:,0],field))
    cut = np.flatnonzero((np.diff(field[order])!=0)|(np.diff(x[order,0])!=0))+1
    support = np.zeros(n,bool)
    columns = {}
    for ids in np.split(order,cut):
        unit = np.median(scale[ids])
        if np.max(abs(scale[ids]/unit-1.))>=2.e-6:
            raise ValueError('The common nuclear scale must agree within an image')
        trajectory = (xy[ids,None,:]-scale[ids,None,None]*disp[ids])/unit
        now = np.exp(x[ids,15].astype(float))/unit**2
        area = now[:,None] * np.exp(-np.column_stack([np.zeros(len(ids)),x[ids,17],x[ids,19]]))
        support[ids] = len(ids)>1
        for tag,matrix in paired(trajectory,area).items():
            if tag not in columns:
                columns[tag] = np.empty((n,matrix.shape[1]))
            columns[tag][ids] = matrix
    joint = columns['joint']
    columns.update(isolated=joint[:,[0,3]],overlap=joint[:,[1,4]],no_closing=joint[:,[0,1,3,4]],
                   short=joint[:,:3],long=joint[:,3:])
    return support,columns


def coverage(joint,support,y,expected):
    n = len(y)
    change = np.any(joint[:,[1,4]]>0.,axis=1)
    events = change[:n] & support[:n] & (y==1)
    if (n>=len(support) or not np.isin(y,[0,1]).all() or int(y.sum())!=expected
            or np.unique(y[support[:n]]).size!=2 or not events.any()):
        raise ValueError('Insufficient completed early events or paired measurements')
    return dict(early_overlap_splits=int(events.sum()),early_supported=int(support[:n].sum()),
                early_overlap=int(change[:n].sum()),query_supported=int(support[n:].sum()),
                query_overlap=int(change[n:].sum()))


def fit_all(x,z,field,y,support,columns):
    """Estimate a correction on completed early rows, keeping study 544's original prior."""
    n = len(y)
    if (x.shape!=(len(field),30) or z.shape!=(len(field),10) or support.shape!=field.shape
            or not np.isfinite(x).all() or not 0.<=z.min()<=z.max()<=1.
            or not np.array_equal(np.unique(x[:n,0]),np.arange(24,36,2))
            or not np.array_equal(np.unique(x[n:,0]),np.arange(36,48,2))
            or not np.isin(y,[0,1]).all() or np.unique(y[support[:n]]).size!=2):
        raise ValueError('Require completed early labels and aligned forward inputs')
    p = anchor(z[:,[0,1,4,9]],int(y.sum()))
    estimates = {'base': p[n:]}
    stats = {}
    for tag in (*columns,'weak','strong'):
        matrix = columns[tag if tag in columns else 'joint']
        penalty = {'weak':16.,'strong':256.}.get(tag,64.)
        estimates[tag],stats[tag] = fit(matrix,p,y,field[:n],support,penalty)
    raw = np.column_stack([x[:,1:],z,support,p])
    for name in ('boost_base','boost_full'):
        model = HistGradientBoostingClassifier(max_iter=100,learning_rate=.05,max_leaf_nodes=15,
                    min_samples_leaf=20,l2_regularization=4.,early_stopping=False,random_state=575)
        extras = np.where(support[:,None],columns['joint'],0.)
        design = raw if name=='boost_base' else np.column_stack([raw,extras])
        model.fit(design[:n],y,sample_weight=balanced(field[:n]))
        estimates[name] = model.predict_proba(design[n:])[:,1]
    return np.column_stack([estimates[tag.removeprefix('exchange_')] for tag in METHODS]),stats
