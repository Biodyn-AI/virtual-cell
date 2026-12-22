"""Select a two-hour forecast for one image using only the completed early block."""
import numpy as np
from scipy.special import expit,logit,softmax

MENU = ('peer_prior','pilot','recent_rate','depth7','depth9','ranked_depth7','timing',
        'six_timing','intact_timing','intact_tree','intact_pool')
METHODS = tuple('selection_'+s for s in (
    'base','global','local','rotated','weak','strong','recent','prior_rate','uniform',
    'cost','reward','constant_cost','global_brier','record_brier','shrunk_brier',
    'shrunk_mix','soft','continuous','joint'))


def menu(z):
    if (z.ndim!=2 or len(z)==0 or z.shape[1]!=10 or not 0.<=z.min()<=z.max()<=1.):
        raise ValueError('Ten aligned finite probability columns required')
    source = z.astype(float,copy=False)
    pilot,recent = logit(source[:,:2].clip(1.e-5,.99999)).T
    mean = (.5*(source[:,4]+source[:,9])).clip(1.e-5,.99999)
    return np.column_stack([expit(logit(mean)+.5*(recent-pilot)),source])


def terms(p):
    d = p-p[:,[0]]
    scale = np.sqrt(np.mean(d**2,axis=0)+.01**2)
    cost = np.mean(d*(p+p[:,[0]]),axis=0)
    return d,scale,cost


def images(field,hour):
    order = np.lexsort((hour,field))
    cut = np.flatnonzero((np.diff(field[order])!=0)|(np.diff(hour[order])!=0))+1
    return np.split(order,cut)


def fit_history(z,field,hour,y):
    """Learn event-specific differences from forecasts whose fitting stopped by hour 24."""
    n = len(z)
    if (not n or field.shape!=(n,) or hour.shape!=(n,) or y.shape!=(n,)
            or not np.isfinite(field).all() or not np.isin(y,[0,1]).all() or not np.any(y)
            or not np.isin(hour,np.arange(24,36,2)).all()):
        raise ValueError('Completed early block with at least one event required')
    p = menu(z)
    rows = images(field,hour)
    records,ix = np.unique(field,return_inverse=True)
    if len(rows)!=6*len(records):
        raise ValueError('Missing early clock')
    standardized = np.zeros_like(p)
    for ids in rows:
        d,s,_ = terms(p[ids])
        standardized[ids] = d/s

    def aggregate(values):
        return np.column_stack([np.bincount(ix,weights=column) for column in values.T])

    def history(keep,fallback=None):
        positive = keep & (y==1)
        sums = aggregate(standardized*positive[:,None])
        events = np.bincount(ix,weights=positive)
        count = np.bincount(ix,weights=keep)
        if not positive.any():
            return sums,events,fallback
        average = (sums/count[:,None]).sum(0)/(events/count).sum()
        return sums,events,average

    sums,events,pool = history(np.ones(n,bool))
    late,late_count,late_pool = history(hour>=30,pool)
    count = np.bincount(ix)
    losses = aggregate((p-y[:,None])**2)
    global_loss = (losses/count[:,None]).mean(0)
    costs = aggregate(p**2-p[:,[0]]**2)/count[:,None]
    rate = np.mean(events/count)
    histories = {}
    joint = (sums+8*pool)/(events[:,None]+8.)
    for j,k in enumerate(records):
        histories[k] = dict(events=int(events[j]),joint=joint[j],rotated=joint[j-1],
                          local=sums[j]/events[j] if events[j] else pool,
                          weak=(sums[j]+2*pool)/(events[j]+2.),
                          strong=(sums[j]+32*pool)/(events[j]+32.),
                          recent=(late[j]+8*late_pool)/(late_count[j]+8.),
                          rate=rate,cost=costs[j],global_brier=global_loss,
                          record_brier=losses[j]/count[j],
                          shrunk_brier=(losses[j]+128*global_loss)/(count[j]+128.))
        histories[k]['global'] = pool
    return histories


def choose(z,history):
    """One action per recording and issue time. The comparison never observes its outcome."""
    p = menu(z)
    if np.ptp(p[:,1]) or np.ptp(p[:,2]):
        raise ValueError('A single image with common pilot and recent rates is required')
    d,s,cost = terms(p)
    a = p[:,0]
    value = 2*a.mean()*s
    reward = value*history['joint']
    score = {k:value*history[k]-cost for k in ('global','local','rotated','weak','strong','recent','joint')}
    score.update(prior_rate=2*p[0,1]*s*history['joint']-cost,uniform=2*history['rate']*s*history['joint']-cost,
                 cost=-cost,reward=reward,constant_cost=reward-history['cost'])
    for k in ('global_brier','record_brier','shrunk_brier'):
        score[k] = -history[k]
    choice = {k:np.argmax(np.round(v,12)) for k,v in score.items()}
    choice['base'] = 0
    forecasts = {k:p[:,j] for k,j in choice.items()}
    best_two = np.argsort(history['shrunk_brier'].round(12),kind='stable')[:2]
    forecasts['shrunk_mix'] = p[:,best_two].mean(1)
    forecasts['soft'] = p@softmax(2*len(p)*score['joint'])
    # Maximize the concave estimated gain on each anchor-to-method line segment.
    g = .5*reward-np.mean(a[:,None]*d,axis=0)
    v = np.mean(d*d,axis=0)
    u = np.divide(g,v,out=np.zeros_like(g),where=v>0.).clip(0.,1.)
    j = np.argmax((2*u*g-u*u*v).round(12))
    choice['continuous'] = j
    forecasts['continuous'] = a+u[j]*d[:,j]
    keys = [k.removeprefix('selection_') for k in METHODS]
    return np.column_stack([forecasts[k] for k in keys]).clip(0.,1.),np.array([choice.get(k,-1) for k in keys])


def forecasts(z,field,hour,histories):
    if (not len(z) or field.shape!=(len(z),) or hour.shape!=field.shape
            or not np.isin(hour,np.arange(36,48,2)).all() or not set(field)<=histories.keys()):
        raise ValueError('Require identified historical assessment clocks and recordings')
    predictions = np.empty((len(z),len(METHODS)))
    selected = []
    for ids in images(field,hour):
        estimates,choices = choose(z[ids],histories[field[ids[0]]])
        predictions[ids] = estimates
        selected.append(choices)
    return predictions,np.array(selected)
