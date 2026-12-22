"""Shared stability factors under heterogeneous, partially observed RNA assays."""
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
import torch
from torch import nn
from xgboost import XGBRegressor

from .systems_decay_inference import training

NAMES = ('latent','neural','boost','common','direct_net','direct_tree','direct_pair',
         'more_neural','more_boost','mean_latent','linear_scale','flat','core','shuffle','raw_tree')
SEEDS = (742,1742,2742)


def posterior(z,a,d):
    observed = np.isfinite(z)
    var = 1./(1.+observed@(a*a/d))
    return var*(np.nan_to_num(z)@(a/d)),var


def maximize(z,m,v):
    """Use the posterior second moment, including uncertainty in the latent score."""
    use = np.isfinite(z).T
    a = (np.nan_to_num(z).T@m)/(use@(m*m+v))
    error = (z-m[:,None]*a)**2+v[:,None]*a**2
    return a,np.maximum(.05,np.nanmean(error,axis=0))


def factor(z,steps=40):
    a,d = np.full(4,.6),np.full(4,.64)
    for _ in range(steps):
        a,d = maximize(z,*posterior(z,a,d))
    return (-a if a[1]+a[2]<0 else a),d


def transform(y,method):
    z = np.full_like(y,np.nan,dtype=float)
    scale = []
    for j in range(y.shape[1]):
        ok = np.isfinite(y[:,j])
        v = y[ok,j]
        if method=='normal':
            z[ok,j] = ndtri((rankdata(v)-.5)/len(v))
            t,index = np.unique(z[ok,j],return_index=True)
            scale.append((t,v[index]))
        elif method=='linear':
            sd = np.std(v)
            sd = sd if sd>1.e-10 else 1.
            z[ok,j] = (v-np.mean(v))/sd
            scale.append((np.mean(v),sd))
        else:
            raise ValueError('Unknown assay transformation')
    return z,scale


def inverse(z,scale):
    return np.column_stack([np.interp(z[:,j],x,y) if np.ndim(x) else x+y*z[:,j]
                            for j,(x,y) in enumerate(scale)])


def decompose(z,method):
    if method=='mean_latent':
        a,d,m = np.ones(4),np.ones(4),np.nanmean(z,axis=1)
    else:
        calibration = z.copy()
        if method=='shuffle':
            rng = np.random.default_rng(742)
            for column in calibration.T:
                ok = np.isfinite(column)
                column[ok] = rng.permutation(column[ok])
        a,d = factor(calibration)
        m,_ = posterior(z,a,d)
    return np.column_stack((m,z-m[:,None]*a)),a,d


class Readout(nn.Module):
    def __init__(self,widths,outputs):
        super().__init__()
        self.encoders = nn.ModuleList(nn.Sequential(
            nn.Linear(k,24 if len(widths)>1 else 96),nn.SiLU(),nn.Dropout(.18)) for k in widths)
        self.head = nn.Sequential(nn.Linear(96,32),nn.SiLU(),nn.Dropout(.08),nn.Linear(32,outputs))

    def forward(self,parts):
        h = torch.cat([f(x) for f,x in zip(self.encoders,parts,strict=True)],1)
        return 3.*torch.tanh(self.head(h)/3.)


def neural(parts,ids,hold,y,seeds,epochs):
    chunks = [torch.from_numpy(a) for a in parts]
    train = [part[ids] for part in chunks]
    test = [part[hold] for part in chunks]
    target = torch.tensor(np.nan_to_num(y),dtype=torch.float32)
    weights = torch.tensor(np.isfinite(y),dtype=torch.float32)
    weights /= torch.sqrt(weights.sum(0))
    weights *= len(y)/weights.sum()
    bank = []
    for seed in seeds:
        torch.manual_seed(seed)
        learner = Readout([v.shape[1] for v in parts],y.shape[1])
        optimizer = torch.optim.AdamW(learner.parameters(),lr=.002,weight_decay=.02)
        rng = torch.Generator().manual_seed(seed)
        for t in range(epochs):
            if t==int(epochs*.75):
                optimizer.param_groups[0]['lr'] = .0005
            for index in torch.randperm(len(ids),generator=rng).split(384):
                value = learner([x[index] for x in train])
                loss = torch.sqrt(.15**2+(value-target[index]).square())
                objective = (loss*weights[index]).sum()/len(index)
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                nn.utils.clip_grad_norm_(learner.parameters(),2.,error_if_nonfinite=True)
                optimizer.step()
        learner.eval()
        with torch.no_grad():
            bank.append(learner(test).numpy())
    return np.mean(bank,axis=0)


def boosted(matrix,ids,hold,y,trees):
    forecasts = []
    for column in y.T:
        visible = np.isfinite(column)
        predictions = []
        for depth in (3,6):
            tree = XGBRegressor(n_estimators=trees,n_jobs=1,learning_rate=.055,
                subsample=.8,colsample_bytree=.5,tree_method='hist',min_child_weight=8,
                max_depth=depth,reg_lambda=4.,max_bin=96,random_state=742+depth)
            tree.fit(matrix[ids[visible]],column[visible])
            predictions.append(tree.predict(matrix[hold]))
        forecasts.append(np.mean(predictions,axis=0))
    return np.column_stack(forecasts)


def fit(x,mask,y,epochs=26,seeds=SEEDS,trees=160,guard=lambda:None):
    ids,_ = training(mask,y)
    data = y[ids]
    z,scale = transform(data,'normal')
    counts = np.isfinite(data).astype(int)
    report = dict(pairs=(counts.T@counts).tolist())
    out = {}
    regular = x.inputs('routes')
    for key in ('latent','mean_latent','linear_scale','flat','core','shuffle'):
        guard()
        u,ref = transform(data,'linear') if key=='linear_scale' else (z,scale)
        targets,a,d = decompose(u,key)
        parts = (x.matrix,) if key=='flat' else x.inputs('core') if key=='core' else regular
        net = neural(parts,ids,mask,targets,seeds,epochs)
        if key=='flat':
            # Only the neural encoder differs from the original latent computation.
            tree = latent_trees
        else:
            features = x.matrix[:,x.block=='core'] if key=='core' else x.matrix
            tree = boosted(features,ids,mask,targets,trees)
        if key=='latent':
            latent_trees = tree
            report.update(loading=a.tolist(),noise=d.tolist())
        common = .5*(net[:,:1]+tree[:,:1])*a
        p = net[:,1:]+net[:,:1]*a
        q = tree[:,1:]+tree[:,:1]*a
        out[key] = inverse(.5*(p+q),ref)
        if key=='latent':
            out.update(neural=inverse(p,scale),boost=inverse(q,scale),common=inverse(common,scale),
                more_neural=inverse(.75*p+.25*q,scale),more_boost=inverse(.25*p+.75*q,scale))
    guard()
    p = neural(regular,ids,mask,z,seeds,epochs)
    q = boosted(x.matrix,ids,mask,z,trees)
    out.update(direct_net=inverse(p,scale),direct_tree=inverse(q,scale),
               direct_pair=inverse(.5*(p+q),scale),raw_tree=boosted(x.matrix,ids,mask,data,trees))
    if set(out)!=set(NAMES):
        raise ValueError('Different competitors')
    estimates = np.stack([out[k] for k in NAMES])
    if not np.isfinite(estimates).all():
        raise ValueError('Nonfinite lifetime')
    return estimates,report
