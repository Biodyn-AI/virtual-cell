"""Use only retained reference labels to estimate the errors of ten predictors."""
from copy import deepcopy

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

from scripts.repeat_five_forecasts import design
from scripts.repeat_five_press import objective
from scripts.repeat_five_shared import predict
from scripts.repeat_percentile_learning import ranks
from scripts.repeat_percentile_projection import project
from scripts.repeat_percentile_score import percentile


METHODS = ('extra_2','extra_8','forest_2','forest_8','expanded_split','expanded_press',
           'initial_narrow','initial_wide','range_narrow','count_range')


def inputs(x, y, queries, block):
    """Only slice visible cells and retained labels. Hold out the same block for everyone."""
    if (block not in range(4) or len(queries)!=len(x) or len(x)<8
            or x.shape!=(len(x),128,5) or y.shape!=(len(x),128,6)
            or any(q.shape!=(len(q),5) for q in queries)):
        raise ValueError('Expected all visible panels and a valid block')
    kept = np.flatnonzero(np.arange(128)//32!=block)
    held = np.arange(32)+32*block
    return x[:,kept], y[:,kept], x[:,held], queries


def refit(prior, x, y, arm, seed, *, steps=128, average_every=8):
    """Scale the reference split in study 370 proportionally to the number retained."""
    n = x.shape[1]
    if (n not in (96,128) or x.shape!=(len(x),n,5) or y.shape!=(len(x),n,6) or len(x)<8
            or arm not in ('split','press') or average_every<1 or steps<2*average_every):
        raise ValueError('Invalid reference dimensions or training settings')
    cut = n*3//4
    visible, paired = (torch.as_tensor(z, dtype=torch.float32) for z in (x,y))
    model = deepcopy(prior).float().train()
    people = torch.Generator().manual_seed(seed)
    cells = torch.Generator().manual_seed(seed+100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4.e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=4.e-6)
    average = torch.optim.swa_utils.AveragedModel(model)
    for step in range(steps):
        ids = torch.randperm(len(x), generator=people)[:8]
        if arm=='split':
            order = torch.rand(len(ids),n,generator=cells).argsort(1)
            position = ids[:,None],order
            values = paired[position]
            prediction,_ = model(visible[position],values[:,:cut])
            loss = (prediction-ranks(values[:,cut:])[0]).square().mean()
        else:
            loss = objective(model,visible[ids],paired[ids],arm)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step >= steps//2 and (step+1) % average_every == 0:
            average.update_parameters(model)
    return average.module.eval()


def forecast(starters, x, y, held, queries, *, steps=128, average_every=8, trees=192):
    if (y.shape!=(len(x),96,6) or x.shape!=(len(x),96,5) or held.shape!=(len(x),32,5)
            or len(queries)!=len(x) or any(len(m)!=2 for m in starters.values())):
        raise ValueError('Expect 96 retained cells and two seeds')
    panels = [np.vstack([a,b,q]) for a,b,q in zip(x,held,queries,strict=True)]
    # Only the visible design is needed. Supply dummy labels for the unused return.
    features = [design(dict(x=p[:128],query=p[128:],y=np.zeros((128,6),dtype=int)))[0] for p in panels]
    train = np.vstack([v[:96] for v in features])
    test = np.vstack([v[96:] for v in features])
    labels = np.vstack([percentile(counts) for counts in y])
    estimates = []
    for factory in (ExtraTreesRegressor,RandomForestRegressor):
        for leaf in (2,8):
            model = factory(n_estimators=trees,min_samples_leaf=leaf,max_features=.75,
                            random_state=365,n_jobs=1)
            values = model.fit(train,labels).predict(test).reshape(len(x),32,6)
            estimates.append(np.stack([project(v) for v in values]))
    visible = [torch.as_tensor(p,dtype=torch.double) for p in panels]
    paired = torch.as_tensor(y,dtype=torch.double)
    for source,arm in [('matched','split'),('matched','press'),('narrow',None),('wide',None),
                       ('narrow','split'),('wide','split')]:
        start = 37801 if source=='matched' else 38101
        outputs = []
        for seed,net in enumerate(starters[source],start):
            fitted = (refit(net,x,y,arm,seed,steps=steps,average_every=average_every)
                      if arm else deepcopy(net).eval())
            with torch.inference_mode():
                out = predict(fitted.double(),visible,paired)
                outputs.append(np.stack([v[:32].numpy() for v in out]))
        mean = (outputs[0]+outputs[1])/2
        estimates.append(np.stack([project(v-v.mean(0)+.5) for v in mean]))
    return np.stack(estimates,axis=1)


def validate(estimates, targets, counts):
    if (estimates.shape!=(len(counts),10,32,6) or targets.shape!=counts.shape
            or not np.isfinite(estimates).all() or estimates.min()<-1.e-12
            or estimates.max()>1.+1.e-12 or abs(estimates.mean(2)-.5).max()>1.e-12):
        raise ValueError('Incomplete or uncentered rank forecasts')
    other = counts[:,None]
    current = counts[:,:,None]
    expected = ((other<current).sum(2)+.5*(other==current).sum(2))/32
    if not np.array_equal(targets,expected):
        raise ValueError('Incorrect within-group midranks')
