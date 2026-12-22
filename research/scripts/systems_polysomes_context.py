"""Cross-fit the 706 estimates. Only this split driver sees the private assay packet."""
from itertools import combinations
import json

import numpy as np
from sklearn.linear_model import Ridge

from scripts import systems_polysomes_staging as stage
from scripts.systems_polysomes_shift import shuffle
from scripts.systems_promoters_score import normal_pressure
from scripts.systems_proteostasis_issue import inventory
from scripts.systems_setpoint_issue import network
from vhcell.systems_polysomes_context import (
    LEGACY, MODES, split_axis,
    calibrate, consensus, fit_experts, smooth_location, stack_matrix,
)


def scramble(blocks,graph,chromosome):
    """Shuffle external annotations together within exact support and chromosome."""
    rng = np.random.default_rng(706)
    perm = np.arange(len(chromosome))
    support = blocks['source'][:,:2]
    for c in np.unique(chromosome):
        for key in np.unique(support,axis=0):
            rows = np.flatnonzero((chromosome==c)&(support==key).all(1))
            perm[rows] = rng.permutation(rows)
    return {k:x[perm] for k,x in blocks.items()},tuple(x[perm] for x in graph)


def predict_split(packet,panel,center,groups,held,blocks,graph,mode):
    """Inner fits are reusable when omitting the same pair of chromosome groups."""
    labels = set(packet['chromosome'][np.isin(groups,held)])
    sliced = stage.calibration(packet,panel,labels)
    idx = sliced['train_idx']
    targets = stage.centered_change(sliced['levels'],np.ones(len(idx),bool),center=center)
    predictions = []
    for r in range(targets['y'].shape[1]):
        split = stage.fold(packet,panel,labels,r+1,center=center)
        if r==0:
            test = split['test_idx']
            np.testing.assert_array_equal(idx,split['train_idx'])
            np.testing.assert_array_equal(targets['y'],split['y_train'])
            model = fit_experts(idx,split['x_train'],targets,blocks,graph,mode)
        np.testing.assert_array_equal(test,split['test_idx'])
        predictions.append(model(test,split['x_test'],r))
    values = {k:np.column_stack([p[k] for p in predictions]) for k in predictions[0]}
    return dict(indices=test,values=values)


def inner_targets(packet,panel,center,groups,outer):
    """Recreate validation contrasts locally without the outer group's levels."""
    labels = set(packet['chromosome'][groups==outer])
    packet_part = stage.calibration(packet,panel,labels)
    idx,levels = packet_part['train_idx'],packet_part['levels']
    y = np.full(levels.shape[:2],np.nan)
    for inner in range(4):
        if inner==outer:
            continue
        validation = groups[idx]==inner
        subset = stage.centered_change(levels,~validation,center=center)
        y[validation] = subset['y'][validation]
    if not np.isfinite(y).all():
        raise ValueError('Incomplete training responses')
    return idx,packet['features'][idx],y


def combine(packet,panel,center,groups,outer,store,blocks,mode):
    """Learn combining weights from genuinely held-out predictions of training genes."""
    train,x,y = inner_targets(packet,panel,center,groups,outer)
    if (outer,) not in store:
        raise ValueError('Missing outer fit')
    full = store[outer,]
    test = full['indices']
    np.testing.assert_array_equal(test,np.flatnonzero(groups==outer))
    names = [name for name in full['values'] if not name.startswith('696.')]
    oof = np.full((*y.shape,len(names)),np.nan)
    for j in range(4):
        if j==outer:
            continue
        pair = tuple(sorted([outer,j]))
        if pair not in store:
            raise ValueError('Missing inner fit')
        held = store[pair]
        use = groups[held['indices']]==j
        np.testing.assert_array_equal(held['indices'][use],train[groups[train]==j])
        oof[groups[train]==j] = np.stack([held['values'][k][use] for k in names],axis=2)
    if not np.isfinite(oof).all():
        raise ValueError('Incomplete inner predictions')
    evidence = np.stack([full['values'][k] for k in names],axis=2)
    location = smooth_location(x)
    support = (np.zeros(len(groups)) if mode=='assay_only' else blocks['source'][:,0])
    z = stack_matrix(oof,x,support[train],location)
    beta = calibrate(z,y)
    # The matrix uses rotation indicators, never the other rotations' inputs.
    query = packet['features'][test]
    evaluation = stack_matrix(evidence,query,support[test],location)
    values = {mode:evaluation@beta}
    info = dict(beta=beta.tolist(),location=location.tolist(),names=names)
    if mode=='integrated':
        values.update(full['values'])
        weights = consensus(oof,y)
        values['convex'] = evidence@weights
        fit = Ridge(alpha=1.).fit(oof.reshape(-1,len(names)),y.ravel())
        values['linear_stack'] = evidence@fit.coef_+fit.intercept_
        keep = [i for i,k in enumerate(names) if not k.startswith('graph_')]
        ablated = calibrate(stack_matrix(oof[:,:,keep],x,support[train],location),y)
        values['no_network'] = stack_matrix(evidence[:,:,keep],query,support[test],location)@ablated
        info.update(convex=weights.tolist(),linear=fit.coef_.tolist(),intercept=float(fit.intercept_),
                    without_graph=ablated.tolist())
    return dict(indices=test,values=values,diagnostic=info)


PLAN = '2cc00f0b68131549322bc109369cdf362cae9f5fb4bc0e1e0619dab07ccb3dae'
INPUTS = {
    'polysomes':('1215a3340ca77e73bed1cbeb6a835f33378cb0d95977526af5fd171eb4c78669','forecast.npz'),
    'polysomes-roster':('d556006903ef9e12b89328455e217a3fba67202c5e207c4a6fbe5384ce6fa1b6','roster.npz'),
    'estradiol':('6dc8d2b193c690df28981410972df2465427a3132c1b7d75dd03194476dba0bc','forecast.npz'),
    'architecture':('1e921e3f69e4e3dd9ffb27e7ba87add21f6e9d7a7341002b75b78caba486350b','architecture.npz'),
}
DIRECT = ('recruitment','unconstrained','immediate','fast','slow','no_transit','fixed_lifetime',
          'hah_only','wang_only','half','double','total','eligible','hah10','hah40','wang40')
PRIOR = ('hah_support','wang_support','measured_lifetime','span_bp','half_min',
         'hah_vehicle','wang_vehicle','hah10','hah40','wang40','wang1','wang2','early','late',
         'total','eligible','recruitment','immediate','unconstrained','slow','no_transit')


def architecture(raw,valid):
    x = raw.copy()
    x[:,:8] = np.log2(1.+x[:,:8])
    mask = np.isfinite(x)
    return np.column_stack((valid,np.where(mask,x,np.nanmedian(x,axis=0)),mask[:,[10,11,13,15]]))


def exogenous(names,bank,d):
    external = {'688.'+name:row[:,0] for name,row in zip(names,bank,strict=True)}
    external.update({'704.'+k:d[k] for k in DIRECT})
    external.update({'704.early':d['early'],'704.late':d['late'],'704.inverted':-d['recruitment'],
                     '704.inverse_total':-d['total'],'704.early_small':.1*d['early'],
                     '704.late_small':.1*d['late'],'704.shrunk':.25*d['recruitment'],
                     '704.expanded':4.*d['recruitment']})
    return external


def groups_for(names):
    return {'original':[k for k in names if k.startswith('688.') or k in {'696.'+l for l in LEGACY}],
            'exogenous':[k for k in names if k.startswith(('688.','704.'))],
            'supervised':[k for k in names if not k.startswith(('688.','704.'))]}


def load_priors(root):
    paths = {}
    for folder,(pin,filename) in INPUTS.items():
        released = root/('2026-12-18-systems-'+folder)/'issued'
        paths[folder] = inventory(released,pin,[filename])[filename]
    with (np.load(paths['polysomes']) as reference,np.load(paths['polysomes-roster']) as roster,
          np.load(paths['estradiol']) as e2,np.load(paths['architecture']) as arch):
        genes = roster['genes']
        for view in (reference,e2,arch):
            np.testing.assert_array_equal(view['genes'],genes)
        d = dict(zip(e2['names'],e2['forecast'].T,strict=True))
        external = exogenous(reference['names'],reference['predictions'],d)
        chemistry = np.column_stack([np.log2(1.+d[k]) if k in
            ('span_bp','half_min','hah_vehicle','wang_vehicle') else d[k] for k in PRIOR])
        blocks = dict(source=roster['bio'],estradiol=chemistry,
                      architecture=architecture(arch['features'],arch['valid']))
        masks = {k:roster[k] for k in ('common','trento','brown','chromosome')}
    graph = []
    for family in network(root/'2026-12-18-systems-atlas',genes):
        block = family.astype(float).tocsr()
        norm = np.sqrt(block.multiply(block).sum(1).A.ravel())
        scale = np.divide(1.,norm,out=np.zeros_like(norm),where=norm>0)
        graph.append(block.multiply(scale[:,None]).tocsr())
    if (len(external)!=115 or not all(np.isfinite(v).all() for v in [*blocks.values(),*external.values()])
            or np.any(external['688.zero']!=0.)):
        raise ValueError('Bad external forecast')
    return dict(blocks=blocks,graph=graph,genes=genes,external=external,**masks)


def run_mode(packet,panel,center,priors,mode,dest,guard=normal_pressure):
    if mode not in MODES or any(not np.array_equal(packet[k],priors[k]) for k in ('genes','chromosome',panel)):
        raise ValueError('Unexpected mode, coding axis or roster')
    dest.mkdir()
    use = priors[panel]
    chromosome = priors['chromosome']
    groups = np.full(len(use),-1,dtype=int)
    groups[use] = split_axis(chromosome[use])
    blocks,graph = priors['blocks'].copy(),priors['graph']
    if mode=='shuffled':
        blocks,graph = scramble(blocks,graph,chromosome)
    permuted = blocks['source'].copy()
    permuted[use] = shuffle(permuted[use],chromosome[use])
    blocks['permuted'] = permuted
    cache = {}
    for size in (1,2):
        for held in combinations(range(4),size):
            guard()
            split = predict_split(packet,panel,center,groups,held,blocks,graph,mode)
            cache[held] = split
            key = ''.join(map(str,held))
            np.savez_compressed(dest/(key+'.npz'),indices=split['indices'],**split['values'])
            print(panel,center,mode,key,len(split['indices']),flush=True)
    diagnostics,values = {},{}
    for outer in range(4):
        guard()
        fit = combine(packet,panel,center,groups,outer,cache,blocks,mode)
        diagnostics[outer] = fit['diagnostic']
        for k,v in fit['values'].items():
            if k not in values:
                values[k] = np.full((use.sum(),v.shape[1]),np.nan)
            values[k][groups[use]==outer] = v
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError('Incomplete prediction coverage')
    (dest/'coefficients.json').write_text(json.dumps(diagnostics,indent=2,allow_nan=False)+'\n')
    return values
