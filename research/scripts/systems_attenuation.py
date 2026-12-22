"""Diagnose signal propagation, signs and transferable amplitude in the frozen 625 model."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from scripts.systems_feedback_score import (RNA, LATE, PROTEIN, REPO, assay, digest,
                                             load_design, match_at_day)
from scripts.systems_proteostasis_issue import ATLAS, assemble, inventory
from vhcell.systems_proteostasis import MODES

MODEL = 'bf0d68f9a8dfba3aa2e05078a50775330265b36947b445f0e1474b0e999667f3'
PLAN = 'f26453eb080ffcd9777b8bc713503eb1802136d323653779cc9f8438fff2c004'
PINS = {'egf-reference':RNA,'protein-reference':PROTEIN,'late-reference':LATE}
RNA_LABS = dict(Kiselev=['GSE69822'],Weizmann=['GSE33538','GSE53405'],
                OHSU=['GSE152409','GSE282654'],Wolfer=['GSE14987'])
SOURCE = {k:'egf-reference' if lab in ('Kiselev','Weizmann') else 'late-reference'
          for lab,series in RNA_LABS.items() for k in series}
SOURCE['protein']='protein-reference'
CORE = ('coding','direct','peer','other')
CODE = ('docs/systems_attenuation_plan.md','scripts/systems_attenuation.py',
        'tests/test_systems_attenuation.py','scripts/systems_proteostasis_issue.py',
        'src/vhcell/systems_proteostasis.py','scripts/systems_feedback_score.py',
        'scripts/systems_transfer_issue.py','scripts/systems_cell_issue.py')


def access(prefix,donor):
    """In source mode even an accidental open of another outcome packet must fail."""
    if donor is not None and donor not in RNA_LABS:
        raise ValueError('Unknown donor')
    roster = RNA_LABS[donor] if donor else SOURCE
    root = os.path.abspath(prefix)+'-'
    allowed = {root+SOURCE[k]+'/score_only/'+k+'.npz' for k in roster}
    seen = set()
    def audit(event,args):
        if event!='open' or not isinstance(args[0],(bytes,str)):
            return
        path = os.path.abspath(os.fsdecode(args[0]))
        if path in allowed:
            if path not in seen:
                print('Measurement',path,flush=True)
                seen.add(path)
        elif ('/score_only/' in path or 'E-MTAB-9881' in path or 'systems-manchester' in path
              or 'GSE69822_RNA-Seq_' in path or path.endswith('.npz') and not
              path.startswith((root+'atlas/issued/',root+'proteostasis/issued/'))):
            raise PermissionError('Blocked ineligible measurement '+path)
    return audit


def distances(signal,direct,clamps):
    """Multi-source breadth first search. Matrices use receiving nodes on rows."""
    n = signal.shape[0]
    depth = np.full(n,-1)
    final = np.full(direct.shape[0],-1)
    depth[clamps]=0
    links = signal.astype(bool)
    targets = direct.astype(bool)
    active = depth==0
    distance = 0
    while active.any():
        distance += 1
        final[(final<0)&(targets@active)] = distance
        active = (depth<0)&(links@active)
        depth[active] = distance
    return depth,final


def align(observation,genes,minutes):
    symbols,t,y = observation
    if len(set(symbols))!=len(symbols) or y.shape!=(len(symbols),len(t)) or np.isinf(y).any():
        raise ValueError('Invalid assay axes')
    index = {name:i for i,name in enumerate(genes)}
    slots = {m:i for i,m in enumerate(minutes)}
    out = np.full((len(genes),len(t)),np.nan)
    ids = [i for i,g in enumerate(symbols) if g in index]
    out[[index[symbols[i]] for i in ids]] = y[ids]
    return out,np.array([slots[m] for m in t])


def multiplier(series):
    """Lowest nonnegative minimizer, with equally weighted assays."""
    ratios,weights = [],[]
    for y,p in series:
        keep = p!=0.
        ratios.append(y[keep]/p[keep])
        weights.append(abs(p[keep])/len(p))
    w = np.concatenate(weights)
    if not len(w):
        return 0.
    z = np.concatenate(ratios)
    perm = np.argsort(z,kind='stable')
    cumulative = np.cumsum(w[perm])
    return max(0.,float(z[perm[np.searchsorted(cumulative,cumulative[-1]/2)]]))


def decomposition(series):
    """Mass-weighted sign errors partition exact improvement over no change."""
    y,p = [np.concatenate(v) for v in zip(*series,strict=True)]
    w = np.concatenate([np.full(len(x),1./(len(x)*len(series))) for x,_ in series])
    def mean(v):
        return float(w@v)
    same = y*p>0.
    a,b = abs(p),abs(y)
    right = mean(a*same)
    wrong = mean(a*~same)
    over = 2.*mean(np.maximum(0.,a-b)*same)
    gain = mean(b-abs(y-p))
    if abs(gain-right+wrong+over)>1.e-12:
        raise ArithmeticError('Sign partition failed')
    valid = (a>1.e-8)&(b>0)
    rate = mean(valid)
    chance = sign = None
    if rate:
        py,pp = mean((y>0)&valid)/rate,mean((p>0)&valid)/rate
        chance = py*pp+(1.-py)*(1.-pp)
        sign = mean(same&valid)/rate
    summary = dict(n=len(y),zero=mean(b),mae=mean(abs(y-p)),amplitude=mean(a),
                   correct_mass=right,wrong_mass=wrong,overshoot=over,gain=gain,
                   derivative=right-wrong,sign_n=int(valid.sum()),sign=sign,chance=chance,
                   over_001=mean(a>.001))
    for label,signs in [('oracle',1.),('reverse',-1.),('perfect',None)]:
        curves = [(v,q*signs if signs else np.sign(v)*abs(q)) for v,q in series]
        scale = multiplier(curves)
        scaled = scale*np.concatenate([q for v,q in curves])
        summary[label+'_gain'] = mean(b-abs(y-scaled))
        summary['scale' if label=='oracle' else label+'_scale'] = scale
    if (summary['oracle_gain']+1e-12<max(0.,gain) or
            (right<=wrong and summary['oracle_gain']>1e-12)):
        raise ArithmeticError('Invalid median bound')
    return summary


def draws(trials,width,n=16384):
    """Rows are the point, all omissions, then common chromosome bootstrap draws."""
    positions = np.random.default_rng(631).integers(width,size=(n,width))
    weights = np.zeros((1+width+n,width))
    weights[0] = 1.
    weights[1:1+width] = 1.-np.eye(width)
    np.add.at(weights[1+width:],(np.arange(n)[:,None],positions),1.)
    means = []
    for c,errors in trials:
        totals = np.stack([np.bincount(c,weights=v,minlength=width) for v in errors.T],axis=1)
        counts = weights@np.bincount(c,minlength=width)
        if (counts==0).any():
            raise ValueError('Empty resampled assay')
        means.append((weights@totals)/counts[:,None])
    return np.mean(means,axis=0)


def summaries(values,mask,minutes):
    if not mask.any():
        return
    x = abs(values[:,mask])
    for t,v in zip([*minutes,'peak'],[*x,x.max(axis=0)],strict=True):
        yield dict(clock=t,n=len(v),mean=v.mean(),median=np.median(v),p95=np.quantile(v,.95),
                   maximum=v.max(),over_001=(v>.001).mean())


def propagation(meta,layers,full,masks):
    net = assemble(meta,layers,'full')
    np.testing.assert_array_equal(net.nodes,full['nodes'])
    np.testing.assert_array_equal(net.support>0,masks['peer'])
    dist,direct_depth = distances(net.signal,net.transcription,net.clamps)
    d = np.full(len(net.genes),-1)
    d[net.direct] = direct_depth
    masks.update(path_1_2=(d>=1)&(d<=2),path_3=d==3,path_4=d==4,path_5plus=d>=5,
                 unreachable=net.direct&(d<0))
    clocks = full['minutes'][1:]
    a,h = full['activity'][1:],full['adaptation'][1:]
    adaptive = a-.65*h
    for level in sorted(np.unique(dist)):
        for name,signal in [('activity',a),('adaptation',h),('effective',adaptive)]:
            for row in summaries(signal,dist==level,clocks):
                yield dict(panel='node_'+str(level),stage=name,**row)
    z = np.asarray([net.drive(v,u) for v,u in zip(a,h,strict=True)])
    matrix = layers['transcription'][:,net.index].astype(float)
    denominator = np.asarray(abs(matrix).sum(axis=1)).ravel()
    denominator[~net.direct] = 1.
    stages = {}
    for key,u in [('raw',a),('adapted',adaptive)]:
        stages[key+'_incoming'] = (abs(matrix)@abs(u).T).T/denominator
        stages[key+'_sum'] = (matrix@u.T).T/denominator
    np.testing.assert_allclose(z[:,net.direct],1.5*np.tanh(stages['adapted_sum'][:,net.direct]),
                               rtol=0.,atol=2.e-14)
    stages['initiation'] = z
    for key in ('precursor','rna','engaged','protein'):
        stages[key] = full[key][1:]
    for endpoint in ('rna','protein'):
        known = np.isfinite(meta[endpoint+'_half_min'])
        masks[endpoint+'_measured'] = net.direct&known
        masks[endpoint+'_default'] = net.direct&~known
    for name,values in stages.items():
        for panel,mask in masks.items():
            if name in ('raw_incoming','adapted_incoming','raw_sum','adapted_sum') and (
                    panel in ('coding','peer','other')):
                continue
            for row in summaries(values,mask,clocks):
                yield dict(panel=panel,stage=name,**row)


def compare(records,panel,unit,predictors,chrom,contrasts,omissions):
    """Re-estimate finite-cell denominators in every draw before averaging assays."""
    labels = list(predictors)
    trials = []
    for y,slots,mask in records:
        i,j = np.where(mask[:,None]&np.isfinite(y))
        forecast = np.stack([curves[slots[j],i] for curves in predictors.values()],axis=1)
        trials.append((chrom[i],abs(forecast-y[i,j,None])))
    roster = sorted(set.union(*(set(c) for c,v in trials)))
    parts = [(np.searchsorted(roster,c),errors) for c,errors in trials]
    estimates = draws(parts,len(roster))
    for name in labels:
        if name=='full':
            continue
        tests = [('full',name)] if not name.startswith('from_') else [(name,'zero'),(name,'full')]
        for candidate,reference in tests:
            x,y = estimates[:,labels.index(candidate)],estimates[:,labels.index(reference)]
            delta = y-x
            excluded = delta[1:1+len(roster)]
            key = dict(panel=panel,unit=unit,model=candidate,reference=reference)
            lo,hi,wide_l,wide_h = np.quantile(delta[-16384:],[.025,.975,.0125,.9875])
            contrasts.append(dict(**key,mae=x[0],reference_mae=y[0],gain=delta[0],
                                  pct=100*delta[0]/y[0],lo95=lo,hi95=hi,lo975=wide_l,hi975=wide_h,
                                  omit_min=excluded.min(),omit_max=excluded.max()))
            omissions.extend(dict(**key,chromosome=c,gain=v) for c,v in zip(roster,excluded,strict=True))


def eligible(prefix,donor,genes,times):
    packets = {}
    for key in RNA_LABS[donor] if donor else SOURCE:
        root = Path(str(prefix)+'-'+SOURCE[key])
        design,hashes = load_design(root,PINS[SOURCE[key]])
        spec = design if key=='protein' else design[key]
        packets[key] = assay(root,key,spec,hashes)
    if not donor:
        packets['matched_rna'],packets['matched_protein'] = match_at_day(
            packets['GSE282654'],packets['protein'])
    return {key:align(packet,genes,times) for key,packet in packets.items()}


def flatten(observation,mask,forecast):
    y,slots = observation
    i,j = np.where(mask[:,None]&np.isfinite(y))
    return y[i,j],forecast[slots[j],i]


def assess(observed,forecasts,chrom,masks,times,scales):
    decomposition_rows,contrasts,omissions = [],[],[]
    programs = {**RNA_LABS,'protein':['protein'],'matched_rna':['matched_rna'],
                'matched_protein':['matched_protein']}
    for group,keys in programs.items():
        endpoint = 'protein' if group.endswith('protein') else 'rna'
        arms = {name:v[endpoint] for name,v in forecasts.items()}
        full = arms['full']
        common = np.median(full,axis=1,keepdims=True)
        arms.update(median=np.broadcast_to(common,full.shape),centered=full-common)
        units = {k:[k] for k in keys}
        if len(keys)>1:
            units[group] = keys
        for panel,mask in masks.items():
            if not mask.any() or panel.startswith('protein' if endpoint=='rna' else 'rna'):
                continue
            estimates = arms.copy()
            if group in RNA_LABS and panel in ('direct','coding'):
                for donor,values in scales.items():
                    if donor!=group:
                        estimates['from_'+donor] = full*values[panel]
            for unit,series in units.items():
                observations = [observed[k] for k in series]
                vals = [flatten(o,mask,full) for o in observations]
                if not all(len(y) for y,p in vals):
                    continue
                title = dict(unit=unit,panel=panel)
                rows = []
                for y,indices in observations:
                    local = []
                    for j,slot in enumerate(indices):
                        valid = np.isfinite(y[:,j])&mask
                        if not valid.any():
                            continue
                        report = decomposition([(y[valid,j],full[slot,valid])])
                        if len(series)==1:
                            decomposition_rows.append(dict(**title,clock=times[slot],**report,
                                                        separate_clock_gain=report['oracle_gain']))
                        local.append((report['oracle_gain'],report['n']))
                    gains,sizes = zip(*local,strict=True)
                    rows.append(np.average(gains,weights=sizes))
                decomposition_rows.append(dict(**title,clock='all',**decomposition(vals),
                                                separate_clock_gain=np.mean(rows)))
                if panel in CORE:
                    compare([(y,s,mask) for y,s in observations],panel,unit,estimates,chrom,
                            contrasts,omissions)
    return dict(errors=decomposition_rows,comparisons=contrasts,omissions=omissions)


def save(path,rows):
    with path.open('x') as out:
        table = csv.DictWriter(out,fieldnames=rows[0])
        table.writeheader()
        table.writerows(rows)


def run(prefix,out,donor=None,pin=None):
    if (donor is None)==(pin is None):
        raise ValueError('Choose a donor or provide the frozen multipliers digest')
    code = {k:digest(REPO/k) for k in CODE}
    if code[CODE[0]]!=PLAN:
        raise ValueError('Protocol mismatch')
    atlas = Path(str(prefix)+'-atlas')/'issued'
    folder = Path(str(prefix)+'-proteostasis')/'issued'
    layers = [] if donor else ['signaling','transcription','pathways','gpr']
    inputs = inventory(atlas,ATLAS,[k+'.npz' for k in ['metadata',*layers]])
    with np.load(inputs['metadata.npz'],allow_pickle=False) as f:
        meta = dict(f)
    genes = meta['genes']
    direct = meta['modeled']
    peer = ~direct&(meta['pathway_reachable']|meta['gpr_reachable'])
    masks = dict(coding=np.ones(len(genes),bool),direct=direct,peer=peer,other=~(peer|direct))
    assert [int(mask.sum()) for mask in masks.values()]==[19301,6486,5482,7333]
    modes = ['full'] if donor else MODES
    model_paths = inventory(folder,MODEL,[k+'.npz' for k in modes])
    forecasts = {}
    for name in modes:
        with np.load(model_paths[name+'.npz'],allow_pickle=False) as f:
            if name=='full':
                times = f['minutes']
                if not donor:
                    full = dict(f)
            np.testing.assert_array_equal(genes,f['genes'])
            np.testing.assert_array_equal(times,f['minutes'])
            pair = {k:f[k] for k in (('rna',) if donor else ('rna','protein'))}
            if name=='zero':
                if any(np.max(abs(v))>1.e-11 for v in pair.values()):
                    raise ValueError('Perturbed rest')
                pair = {k:np.zeros_like(v) for k,v in pair.items()}
            forecasts[name] = pair
    registration = dict(code=code,atlas=ATLAS,model=MODEL)
    if donor:
        measurements = eligible(prefix,donor,genes,times)
        scales = {k:multiplier([flatten(o,masks[k],forecasts['full']['rna'])
                               for o in measurements.values()]) for k in ('coding','direct')}
        receipt = dict(**registration,donor=donor,series=RNA_LABS[donor],scales=scales)
        with (out/(donor+'.json')).open('x') as f:
            json.dump(receipt,f,indent=2,allow_nan=False)
        return
    from scipy import sparse
    if digest(out/'sources.sha256')!=pin:
        raise ValueError('Changed source pin')
    lines = (out/'sources.sha256').read_text().splitlines()
    files = {f:v for v,f in (line.split('  ',1) for line in lines)}
    scales = {}
    for lab,series in RNA_LABS.items():
        file = out/(lab+'.json')
        if digest(file)!=files[file.name]:
            raise ValueError('Changed source fit')
        receipt = json.loads(file.read_bytes())
        if receipt!=dict(**registration,donor=lab,series=series,scales=receipt['scales']):
            raise ValueError('Unrecognized source')
        scales[lab] = receipt['scales']
    graphs = {k:sparse.load_npz(inputs[k+'.npz']) for k in layers}
    stages = list(propagation(meta,graphs,full,masks))
    observed = eligible(prefix,None,genes,times)
    tables = assess(observed,forecasts,meta['chromosome'],masks,times,scales)
    tables['stages'] = stages
    inventory_out = {}
    for name,rows in tables.items():
        path = out/(name+'.csv')
        save(path,rows)
        inventory_out[path.name] = dict(rows=len(rows),sha256=digest(path))
    if code!={k:digest(REPO/k) for k in CODE}:
        raise ValueError('Code changed during run')
    with (out/'assessed.json').open('x') as f:
        json.dump(dict(**registration,sources=pin,measurements=PINS,files=inventory_out),f,indent=2)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--donor',choices=RNA_LABS)
    parser.add_argument('--pin')
    args = parser.parse_args()
    sys.addaudithook(access(args.prefix,args.donor))
    run(**vars(args))
