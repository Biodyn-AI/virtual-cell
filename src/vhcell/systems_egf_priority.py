"""Study 873. Conditional probability scores for a signed extreme RNA change."""
import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn
from xgboost import XGBClassifier

from vhcell import systems_egf_covariance as cov

NAMES = ('priority','nested','direct','boost','logistic','no_static','early')


def targets(y,fold):
    """Nine disjoint bins. Share mass across tied observations at each cutoff."""
    if y.ndim!=1 or fold.shape!=y.shape or not np.isfinite(y).all() or np.any(abs(y)>1):
        raise ValueError('Invalid visible changes')
    bins = np.zeros((len(y),9))
    for group in np.unique(fold):
        keep = fold==group
        response = y[keep]
        magnitude = abs(response)
        previous = np.zeros(len(response))
        for j,quota in enumerate((2,5,10,20)):
            count = (len(response)*quota+99)//100
            threshold = np.partition(magnitude,-count)[-count]
            above = magnitude>threshold
            ties = magnitude==threshold
            selected = above+ties*((count-above.sum())/ties.sum())
            mass = selected-previous
            bins[keep,2*j] = mass*(response<0)
            bins[keep,2*j+1] = mass*(response>0)
            previous = selected
    bins[:,8] = 1.-bins[:,:8].sum(1)
    return bins


def signed(probability):
    if (probability.ndim!=2 or probability.shape[1]!=3 or (probability<0).any()
            or not np.allclose(probability.sum(1),1.,atol=1.e-6)):
        raise ValueError('Invalid event probabilities')
    left,right = probability[:,:2].T
    return np.where(left>right,-left,right)


def network(x,train,bins,seeds,epochs):
    """A categorical density with extra loss on its cumulative tail probabilities."""
    features = torch.as_tensor(x,dtype=torch.float32)
    y = torch.as_tensor(bins,dtype=torch.float32)
    fit,hold = features[train],features[~train]
    nested = y.shape[1]==9
    estimates = []
    def marginal(z,width):
        left,right = z[:,:2*width].reshape(-1,width,2).sum(1).unbind(1)
        return torch.stack((left,right,z[:,2*width:].sum(1)),1)
    for seed in seeds:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Dropout(.18),
                            nn.Linear(64,32),nn.SiLU(),nn.Linear(32,y.shape[1]))
        opt = torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.04)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0004)
        for _ in range(epochs):
            for batch in torch.randperm(len(fit)).split(512):
                raw = net(fit[batch])
                truth = y[batch]
                loss = nn.functional.cross_entropy(raw,truth)
                if nested:
                    prob = raw.softmax(1)
                    for width in (2,3,4):
                        observed = marginal(truth,width)
                        estimate = marginal(prob,width)
                        loss = loss-.5*(observed*estimate.clamp_min(1.e-9).log()).sum(1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            scheduler.step()
        net.eval()
        with torch.no_grad():
            prob = net(hold).softmax(1)
            estimates.append((marginal(prob,2) if nested else prob).numpy())
    return np.mean(estimates,0)


def predict(p,bio,train,folds,y,column,seeds=tuple(range(873,881)),epochs=16):
    if (p.shape!=(len(train),21,3) or train.dtype!=bool or train.shape!=(len(p),)
            or len(bio)!=len(p) or y.shape!=(train.sum(),) or len(np.unique(folds))!=3
            or not np.isfinite(p).all() or not np.isfinite(bio).all()):
        raise ValueError('Invalid shortlist inputs')
    bins = targets(y,folds)
    tail = bins[:,:4].reshape(-1,2,2).sum(1)
    events = np.column_stack((tail,bins[:,4:].sum(1)))
    # Duplicate only ambiguous rows, with fractional weights for tied cutoffs.
    rows,classes = np.nonzero(events)
    if not np.array_equal(np.unique(classes),np.arange(3)):
        raise ValueError('Missing signed class')
    def classifier(model,x):
        model.fit(x[train][rows],classes,sample_weight=events[rows,classes])
        return model.predict_proba(x[~train])
    def fit(bank,static):
        x = cov.design(bank,static,train,column,'own')
        nested = network(x,train,bins,seeds,epochs)
        direct = network(x,train,events,seeds,epochs)
        tree = XGBClassifier(n_estimators=90,max_depth=3,learning_rate=.06,min_child_weight=5,
                             subsample=.85,colsample_bytree=.8,max_bin=64,n_jobs=1,
                             tree_method='hist',random_state=873)
        boost = classifier(tree,x)
        return x,.6*nested+.2*direct+.2*boost,nested,direct,boost
    x,*estimates = fit(p,bio)
    estimates.append(classifier(LogisticRegression(C=.25,max_iter=500),x))
    for bank in (p,p[:,:9]):
        estimates.append(fit(bank,np.empty((len(p),0)))[1])
    return np.stack(list(map(signed,estimates)))
