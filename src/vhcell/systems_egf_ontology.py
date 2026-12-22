"""Study 871. Conditional RNA response messages and temporal graph attention."""
import numpy as np
import torch
from torch import nn


NAMES = ('ontology','no_map','no_sign','no_history','no_context','flat')
SEEDS = (871,1871,2871)
EPOCHS = 14


def aggregate(query,source,y,minimum,maximum):
    """Align signed responses through each process and pool over a query's memberships."""
    degree = abs(source).sum(0).A1
    use = (degree>=minimum)&(degree<=maximum)
    donors = source[:,use].T
    receivers = query[:,use]
    support = abs(donors)@np.isfinite(y).astype(np.float32)
    total = donors@np.nan_to_num(y)
    available = abs(receivers)@(support>0).astype(np.float32)
    # Both summaries shrink sparse terms. Large terms carry more weight in the second.
    return np.hstack([(receivers@(total/(support+6.)**exponent))/np.maximum(1.,available)
                      for exponent in (1.,.5)])


def peers(line,train,y):
    """Nearest and opposite cell-line expression profiles, with only training donors."""
    x = line[:,4:]
    x = x/np.linalg.norm(x,axis=1,keepdims=True).clip(.01)
    bank = x[train].T.copy()
    k = min(48,len(y))
    out = []
    for query in np.array_split(x[~train],int((~train).sum()//192)+1):
        similarity = query@bank
        local = []
        for direction in (1.,-1.):
            top = np.argpartition(direction*similarity,-k,axis=1)[:,-k:]
            score = np.take_along_axis(similarity,top,axis=1)*direction
            weight = np.maximum(0.,score)**3
            # Normalize each query to retain the observed variation in concentration.
            weight /= weight.max(1,keepdims=True).clip(.001)
            support = (np.isfinite(y[top])*weight[:,:,None]).sum(1)
            total = (np.nan_to_num(y[top])*weight[:,:,None]).sum(1)*direction
            local.append(np.hstack([total/(support+6.),total/np.sqrt(support+6.)]))
        out.append(np.stack(local,axis=1))
    return np.concatenate(out)


def anchor(blocks,train,y):
    """Global fallback. A fixed projection caps the width of high-dimensional views."""
    rng = np.random.default_rng(871)
    features = []
    for x in blocks:
        if x.shape[1]>256:
            x = x@rng.standard_normal((x.shape[1],160),dtype=np.float32)/np.sqrt(float(x.shape[1]))
        features.append(x/np.sqrt(np.mean(np.sum(x[train]**2,axis=1))).clip(.01))
    x = np.column_stack(features).astype(np.float64)
    fit = x[train]
    gram = fit.T@fit
    gram.flat[::len(gram)+1] += 18.
    beta = np.linalg.solve(gram,fit.T@(np.nan_to_num(y)/np.isfinite(y).mean(0)))
    signal = x[~train]@beta
    return np.hstack((signal,signal)).astype(np.float32)


def location_scale(y):
    center = np.nanmedian(y,axis=0)
    return center,np.nanmedian(abs(y-center),axis=0).clip(1.e-5)


def validate(y,train):
    if (y.shape!=(len(train),11) or train.dtype!=bool or train.all() or np.isinf(y).any()
            or np.any(np.isfinite(y[~train])) or (abs(y[:,8:])>1).any()
            or np.any(np.isfinite(y[train]).sum(0)<2)):
        raise ValueError('Invalid visible responses or leaked holdout')


def messages(layers,blocks,y,train):
    validate(y,train)
    center,mad = location_scale(y[train])
    z = (2*np.arcsinh((y[train]-center)/(2*mad))).clip(-5.,5.).astype(np.float32)
    direct,process,signed = [v.astype(np.float32) for v in layers]
    routes = [(direct,direct,2,1000),(process,process,2,40),(process,process,41,1000),
              (signed,signed,2,1000),(process,signed,2,1000),(signed,process,2,1000)]
    graph = np.stack([aggregate(q[~train],s[train],z,lo,hi) for q,s,lo,hi in routes],axis=1)
    x = np.concatenate((graph,peers(blocks[-1],train,z),anchor(blocks,train,z)[:,None,:]),axis=1)
    if x.shape!=(int((~train).sum()),9,22) or not np.isfinite(x).all():
        raise ValueError('Invalid donor messages')
    return x.astype(np.float32)


def inputs(mode,x):
    """Unseen channels are constant across all genes in the corresponding ablation."""
    x = x.copy()
    if mode=='no_map':
        x[:,:6] = 0.
    if mode=='no_sign':
        x[:,3:6] = 0.
    if mode=='no_context':
        x.fill(0.)
    if mode=='no_history':
        x[:,:,:8] = 0.
        x[:,:,11:19] = 0.
    return x


class Attention(nn.Module):
    def __init__(self,widths,mode):
        super().__init__()
        self.mode = mode
        self.encode = nn.ModuleList(nn.Sequential(nn.Dropout(p),nn.Linear(d,32))
            for d,p in zip(widths,(.04,.15,.10,.10),strict=True))
        self.mix = nn.Sequential(nn.Linear(128,80),nn.SiLU(),nn.Dropout(.16),nn.Linear(80,48),nn.SiLU())
        self.base = nn.Linear(48,22)
        if mode=='flat':
            self.dense = nn.Sequential(nn.Linear(48+9*22,64),nn.SiLU(),nn.Dropout(.12),nn.Linear(64,11))
            return
        self.slot = nn.Parameter(torch.randn(9,8)*.25)
        self.token = nn.Sequential(nn.Linear(22+8,24),nn.SiLU(),nn.Linear(24,8+11))
        self.query = nn.Linear(48,11*8)
        self.gate = nn.Linear(48,11)
        # Interpolate early normalized responses on a logarithmic time axis.
        t = torch.tensor([15.,40.,90.,180.,300.])
        dt = torch.log(torch.tensor([[120.],[240.],[120.]])/t)
        self.register_buffer('clock',torch.softmax(-.5*(dt/.65)**2,dim=1))

    def forward(self,blocks,x,p):
        encoded = [layer(v) for layer,v in zip(self.encode,blocks,strict=True)]
        state = self.mix(torch.cat(encoded,1))
        mu,logscale = self.base(state).chunk(2,dim=1)
        if self.mode=='flat':
            mu = mu+self.dense(torch.cat((state,x.flatten(1)),1))
        else:
            features = torch.cat((x,self.slot.expand(len(x),-1,-1)),dim=-1)
            keys,values = self.token(features).split((8,11),dim=-1)
            query = self.query(state).view(-1,11,8)
            weights = torch.softmax(torch.bmm(query,keys.transpose(1,2))*.35,dim=-1)
            local = (weights*(values+x[:,:,:11]).transpose(1,2)).sum(-1)
            mu = mu+torch.sigmoid(self.gate(state))*local
            if self.mode!='no_history':
                # The local slope of a percentile shift is smaller at both extremes.
                early = mu[:,:5]@self.clock.T
                mu = torch.cat((mu[:,:8],mu[:,8:]+.65*(4*p*(1-p))*early),1)
        return mu,1.5*torch.tanh(logscale/1.5)


def estimate(mode,blocks,percentile,messages,y,train,seeds=SEEDS,epochs=EPOCHS):
    validate(y,train)
    if (mode not in NAMES or len(blocks)!=4 or messages.shape!=(len(y),9,22)
            or not np.isfinite(messages).all() or percentile.shape!=(len(y),)
            or not np.isfinite(percentile).all() or np.any((percentile<0)|(percentile>1))):
        raise ValueError('Invalid model input')
    center,mad = location_scale(y[train])
    target = (y[train]-center)/mad
    weight = np.isfinite(target)/np.isfinite(target).mean(0)
    weight[:,:8] *= 0. if mode=='no_history' else .35
    if mode=='no_history':
        target[:,:8] = 0.
    context = inputs(mode,messages)
    context = context/np.maximum(context[train].std(0),.04)
    def tensor(z):
        return torch.as_tensor(z,dtype=torch.float32)
    features = [tensor(v) for v in blocks]
    x,p = tensor(context.clip(-6.,6.)),tensor(percentile[:,None])
    weights,truth = tensor(weight),tensor(np.nan_to_num(target))
    fit = torch.as_tensor(np.flatnonzero(train))
    hold = torch.as_tensor(np.flatnonzero(~train))
    forecasts = []
    for seed in seeds:
        torch.manual_seed(seed)
        network = Attention([v.shape[1] for v in features],mode)
        optimizer = torch.optim.AdamW(network.parameters(),lr=.002,weight_decay=.06)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.0002)
        def apply(rows):
            return network([v[rows] for v in features],x[rows],p[rows])
        for _ in range(epochs):
            network.train()
            for batch in torch.randperm(len(fit)).split(512):
                mu,scale = apply(fit[batch])
                cost = torch.sqrt((mu-truth[batch])**2+.06**2)
                loss = ((cost*(.4+.6*torch.exp(-scale))+.6*scale)*weights[batch]).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(),2.)
                optimizer.step()
            schedule.step()
        network.eval()
        with torch.no_grad():
            forecasts.append(apply(hold)[0][:,8:].numpy()*mad[8:]+center[8:])
    return np.mean(forecasts,axis=0).clip(-1.,1.)
