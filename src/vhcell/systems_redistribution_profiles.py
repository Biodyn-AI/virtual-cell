"""Study 793. Learn the two condition-specific gaps jointly with the RNA contrast."""
import numpy as np
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
import torch
from torch import nn
from torch.nn import functional as F

from vhcell import systems_regional as regional
from vhcell import systems_response_basis as atlas
from vhcell.systems_decay_inference import standardize
from vhcell.systems_polysomes_context import _smooth_terms


SEEDS = (793,1793,2793)
INDIVIDUAL = ['profile_median', 'profile_direct', 'profile_gap',
              'profile_no_atlas', 'profile_scrambled', 'profile_no_starts', 'profile_no_aux',
              'profile_flat', 'profile_boost', 'profile_ridge']
ABLATIONS = INDIVIDUAL[3:7]


def profiles(panels,train):
    """Shuffle within each side separately. Held expression cannot change a training shuffle."""
    stats,relative = [np.column_stack(v) for v in zip(*map(atlas.profile,panels),strict=True)]
    order = np.arange(len(train))
    for mask in (train,~train):
        indices = np.flatnonzero(mask)
        order[indices] = indices[atlas.permutation(stats[mask],train[mask])]
    return standardize(np.column_stack((stats,relative)),train),order


def labels(packet):
    # The target equals the reference total-minus-poly gap minus its exposed counterpart.
    low = regional.other_gap(packet['x'])
    target = packet['labels']
    y = target['y']
    return np.stack((y,target['total'],target['poly'],low,low-y),axis=2)


class Gaps(nn.Module):
    def __init__(self,widths,mode):
        super().__init__()
        self.mode = mode
        assay,transcript,normal,starts = widths
        if mode=='profile_flat':
            self.flat = nn.Sequential(nn.Linear(sum(widths),64),nn.SiLU(),nn.Dropout(.2),
                                      nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))
            return
        self.assay = nn.Linear(assay,32)
        self.transcript = nn.Sequential(nn.Dropout(.2),nn.Linear(transcript,32))
        self.atlas = nn.Sequential(nn.Dropout(.2),nn.Linear(normal,32))
        self.leader = nn.Linear(starts,32)
        self.head = nn.Sequential(nn.Linear(128,48),nn.SiLU(),nn.Dropout(.12),
                                  nn.Linear(48,24),nn.SiLU(),nn.Linear(24,8))

    def forward(self,x,t,n,s):
        if self.mode=='profile_flat':
            return self.flat(torch.cat((x,t,n,s),1))
        obs = self.assay(x)
        ref = self.atlas(n)
        if self.mode=='profile_no_atlas':
            ref = torch.zeros_like(ref)
        props = self.transcript(t)
        if self.mode!='profile_no_starts':
            props = props+self.leader(s)
        return self.head(torch.cat((F.silu(obs),F.silu(ref),F.silu(props),
                                    torch.tanh(obs)*(ref+props)),1))


def network(blocks,scaled,mode,seed,epochs):
    torch.manual_seed(seed)
    n,r = scaled.shape[:2]
    targets = torch.tensor(scaled.reshape(n*r,5),dtype=torch.float32)
    net = Gaps([v.shape[-1] for v in blocks],mode)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.035)
    rng = np.random.default_rng(seed)
    offset = rng.integers(r,size=n)
    for epoch in range(epochs):
        if epoch==epochs*3//4:
            optimizer.param_groups[0]['lr'] = .001
        order = rng.permutation(n)
        for start in range(0,n,512):
            rows = order[start:start+512]
            views = rows*r+(offset[rows]+epoch)%r
            out = net(blocks[0][views],*(v[rows] for v in blocks[1:]))
            if mode=='profile_flat':
                loss = (out[:,0]-targets[views,0]).abs().mean()
            else:
                loss = regional.objective(out[:,:7],targets[views,:4],
                                          'no_aux' if mode=='profile_no_aux' else 'full')
                if mode!='profile_no_aux':
                    loss = loss+.25*F.smooth_l1_loss(out[:,7],targets[views,4],beta=.25)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),3.)
            optimizer.step()
    return net.eval()


def fit(packet,blocks,seeds=SEEDS,epochs=15,trees=95):
    props,normal,starts,order = blocks
    idx,x = packet['indices'],packet['x']
    n,r = x.shape[:2]
    mask = np.zeros(len(props),bool)
    mask[idx] = True
    if (mask.sum()!=n or r not in (2,3,4) or x.shape!=(n,r,6)
            or not np.array_equal(np.sort(order),np.arange(len(mask)))
            or not np.array_equal(mask[order],mask)):
        raise ValueError('Invalid split or permutation')
    smooth = _smooth_terms(x.reshape(n*r,6))
    center,scale = smooth.mean(0),smooth.std(0).clip(min=.05)
    def assay(pair,rotation):
        view = ((_smooth_terms(pair)-center)/scale).clip(-5.,5.)
        return torch.tensor(np.column_stack((view,np.eye(r)[rotation])),dtype=torch.float32)
    views = assay(x.reshape(n*r,6),np.tile(np.arange(r),n))
    def features(views,rows,mode):
        use = order[rows] if mode=='profile_scrambled' else rows
        return (views,torch.from_numpy(props[rows]),torch.from_numpy(normal[use]),
                torch.from_numpy(starts[rows]))
    raw = labels(packet)
    if not np.isfinite(raw).all():
        raise ValueError('Missing training targets')
    scales = np.maximum(.001,1.4826*np.median(np.abs(raw),axis=(0,1)))
    scaled = np.clip(raw/scales,-25.,25.)
    nets = {}
    for mode in ('full',*ABLATIONS,'profile_flat'):
        selected = features(views,idx,mode)
        nets[mode] = [network(selected,scaled,mode,seed,epochs) for seed in seeds]
    repeated = np.repeat(idx,r)
    conventional = np.column_stack(features(views,repeated,'full'))
    y = raw[:,:,0].ravel()
    linear = Ridge(alpha=1500.).fit(conventional,y)
    boost = XGBRegressor(objective='reg:absoluteerror',n_estimators=trees,max_depth=4,
                         min_child_weight=60,learning_rate=.065,colsample_bytree=.65,
                         subsample=.9,max_bin=80,n_jobs=1,random_state=793,
                         tree_method='hist').fit(conventional,y)

    @torch.no_grad()
    def predict(rows,pair,rotation):
        if (pair.shape!=(len(rows),6) or not np.isfinite(pair).all()
                or mask[rows].any() or rotation not in range(r)):
            raise ValueError('Expected a single reference rotation on held genes')
        obs = assay(pair,np.full(len(rows),rotation))
        answers = {}
        for mode,models in nets.items():
            entry = features(obs,rows,mode)
            outputs = [m(*entry) for m in models]
            if mode=='profile_flat':
                answers[mode] = np.mean([o[:,0].numpy() for o in outputs],0)*scales[0]
                continue
            decoded = np.mean([regional.decode(o) for o in outputs],0)*scales[0]
            if mode=='full':
                answers['profile_median'] = decoded[:,0]
                answers['profile_direct'] = decoded[:,2]
                gaps = np.mean([o[:,6:8].double().numpy() for o in outputs],0)*scales[3:5]
                answers['profile_gap'] = gaps[:,0]-gaps[:,1]
            else:
                answers[mode] = decoded[:,0]
        matrix = np.column_stack(features(obs,rows,'full'))
        answers['profile_boost'] = boost.predict(matrix)
        answers['profile_ridge'] = linear.predict(matrix)
        return answers
    return predict
