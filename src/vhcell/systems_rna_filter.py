"""Learn how independent harvests support RNA responses over a complete source course."""
import numpy as np
import torch
from torch import nn

TIMES = np.array([20,40,60,120,240,480])
MODES = ('filter','no_introns','no_exons','no_peers','no_nuclear','no_local','shuffle')


def sample(packet, split):
    """Only these complementary measurements reach the feature computation."""
    if split not in (0,1,2):
        raise ValueError('Unknown harvest split')
    x = {name:packet['pair_'+name][split,:,:,1:].copy()
         for name in ('log2fc','mad','variance')}
    x['baseline'] = packet['pair_baseline'][split].copy()
    x['retained'] = packet['retained'].astype(float)
    return x, packet['single_log2fc'][split,0,:,1:].copy()


def accumulate(x, half):
    """Exact first-order response to linear interpolation of positive input fold."""
    if not np.all(np.isfinite(half) & (half>0)):
        raise ValueError('Invalid RNA half-time')
    rate = np.log(2.)/half
    previous = value = np.ones(len(x))
    output = []
    for end,dt in zip(np.exp2(x.T),np.diff(np.r_[0,TIMES]),strict=True):
        h = rate*dt
        loss = -np.expm1(-h)
        value = value + (previous-value)*loss + (end-previous)*(1.-loss/h)
        output.append(np.log2(value))
        previous = end
    return np.array(output).T


def neighbors(a, x):
    """Signed two-step messages, normalizing by observed absolute path weight."""
    mag = abs(a)
    diagonal = a.multiply(a).sum(axis=1).A
    present = np.isfinite(x)
    z = np.where(present,x,0.)
    linked = a@(a.T@z)-diagonal*z
    total = mag@(mag.T@present.astype(float))-diagonal*present
    return np.divide(linked,total,out=np.full_like(x,np.nan),where=total>1.e-10)


def centered(x):
    out = x.copy()
    for j in range(out.shape[1]):
        observed = np.isfinite(out[:,j])
        if observed.any():
            out[observed,j] -= np.median(out[observed,j])
    return out


def design(x,nuclear,genes,half,graph,mode):
    """Each position has a full view and one suppressing its focal exonic reading."""
    if mode not in MODES:
        raise ValueError(mode)
    exon,intron,proximal,distal = (centered(z) for z in x['log2fc'])
    if mode=='no_introns':
        intron[:] = proximal[:] = distal[:] = np.nan
    if mode=='no_local':
        half,genes = np.full_like(half,240.),np.zeros_like(genes)
    if mode=='no_nuclear':
        nuclear = np.full_like(nuclear,np.nan)
    if mode=='shuffle':
        order = np.random.default_rng(719).permutation(len(half))
        graph = tuple(block[order] for block in graph)
    peers = ([neighbors(block,exon) for block in graph] if mode!='no_peers'
             else [np.full_like(exon,np.nan)]*3)
    # Whole introns and their positional contrast refer to different observables.
    mature = accumulate(intron,half)
    fast = accumulate(intron,np.full(len(half),30.))
    smooth = (np.column_stack([np.zeros(len(exon)),exon[:,:-1]])+2*exon+
              np.column_stack([exon[:,1:],exon[:,-1]]))/4.
    zero = np.zeros_like(exon)
    time = np.broadcast_to(np.log2(TIMES/60.)/3.,zero.shape)
    info = [time,np.abs(time),np.broadcast_to(np.log2(half[:,None]/240.)/3.,zero.shape)]
    info.extend(np.broadcast_to(g[:,None],zero.shape) for g in genes.T)
    for k in (0,1):
        signal = exon if k==0 else intron
        observed = np.isfinite(signal)
        for column in (np.sqrt(x['variance'][k]),x['mad'][k],
                       (x['baseline'][k,:,None]-7.)/4.,
                       np.log1p(x['retained'][k,:,None])/4.):
            info.append(np.where(observed,column,0.))
    info.extend((proximal-distal,np.abs(exon-intron),np.abs(exon-nuclear[:,:,0])))
    # Shared messages are computed once, excluding the focal row in both views.
    raw = np.stack([zero,exon,smooth,intron,mature,fast,*nuclear.transpose(2,0,1),*peers],-1)
    weights = np.isfinite(raw)
    values = np.nan_to_num(raw).clip(-5.,5.).astype('f')
    context = np.nan_to_num(np.stack(info,-1)).clip(-4.,4.).astype('f')
    masked = values.copy()
    masked[:,:,1:3] = 0.
    available = weights.copy()
    available[:,:,1:3] = False
    hidden = context.copy()
    hidden[:,:,3+genes.shape[1]:7+genes.shape[1]] = 0.
    hidden[:,:,-2:] = 0.
    if mode=='no_exons':
        values,weights,context = masked,available,hidden
    views = np.stack([values,masked],2)
    masks = np.stack([weights,available],2)
    context = np.stack([context,hidden],2)
    features = np.concatenate([views,abs(views),masks,context],axis=-1)
    return features,views,masks

def fit(inputs,y,hold,seed,steps=144,controls=True):
    """No fitted coefficient or centering statistic sees a held label."""
    if not (hold.dtype==bool and hold.shape==(len(y),) and hold.any()):
        raise ValueError('Bad held chromosome mask')
    train = np.flatnonzero(~hold & np.isfinite(y).all(1))
    if not len(train):
        raise ValueError('No exonic training observations')
    target = torch.tensor(y[train]-np.median(y[train],axis=0),dtype=torch.float32)
    source = tuple(torch.from_numpy(z[train]) for z in inputs)
    test = tuple(torch.from_numpy(z[hold,:,0].reshape(-1,z.shape[-1])) for z in inputs)
    p,m = test[0].shape[-1],test[1].shape[-1]
    result = {}
    for key in (('filter','free') if controls else ('filter',)):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = nn.Sequential(nn.Linear(p,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),
                            nn.Linear(16,m+1 if key=='filter' else 1))
        optimizer = torch.optim.AdamW(net.parameters(),lr=.007,weight_decay=.025)
        def predict(features,values,mask):
            logits = net(features)
            if key=='free':
                return logits[:,0]
            weights = logits[:,:m].masked_fill(~mask,-torch.inf).softmax(-1)
            return (weights*values).sum(-1)*(2.*logits[:,m].sigmoid())
        for _ in range(steps):
            # One third of focal readings are hidden. Their neighboring genes remain.
            i = rng.integers(len(train),size=1024)
            t = rng.integers(6,size=len(i))
            v = (rng.integers(3,size=len(i))==0).astype(int)
            pred = predict(*(z[i,t,v] for z in source))
            loss = torch.sqrt((pred-target[i,t]).square()+.01).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            result[key] = predict(*test).numpy().astype(float).reshape(-1,6)
    if controls:
        features,values,mask = test
        result['equal'] = (values.sum(1)/mask.sum(1)).numpy().astype(float).reshape(-1,6)
        # Closed-form ridge with the same two-to-one balance of observation types.
        gram,rhs = np.eye(p)*100.,np.zeros(p)
        for k,w in enumerate((2/3,1/3)):
            matrix = source[0][:,:,k].reshape(-1,p).numpy().astype(float)
            gram += w*(matrix.T@matrix)
            rhs += w*(matrix.T@target.numpy().reshape(-1))
        result['linear'] = (features.numpy()@np.linalg.solve(gram,rhs)).reshape(-1,6)
    if not all(np.isfinite(z).all() for z in result.values()):
        raise ValueError('Nonfinite estimates')
    return result


def expand(anchors,clock,reference=None):
    """Keep all six measured anchors and propagate the last one explicitly."""
    full = np.zeros((len(clock),len(anchors)))
    times = np.r_[0,TIMES]
    points = np.vstack([full[0],anchors.T])
    for j,t in enumerate(clock):
        k = np.searchsorted(times,t,side='right')
        if k==len(times):
            full[j] = points[-1]
        elif k==0:
            raise ValueError('Negative clock')
        else:
            w = (t-times[k-1])/(times[k]-times[k-1])
            full[j] = points[k-1]*(1-w)+points[k]*w
    if reference is not None:
        after = clock>TIMES[-1]
        full[after] += reference[after]-reference[clock==TIMES[-1]]
    return full
