"""Issue source-only comparison methods for a third, historical RNA experiment."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from scripts.systems_anchor_issue import auxiliary, roster
from scripts.systems_noise_issue import (LABELS, PRIOR, RNA, REPO, aligned, assay, digest,
                                         load_design, source_counts, validate_counts)
from scripts.systems_observer_issue import instrument_maps, reference_tables
from vhcell import systems_mixture, systems_noise
from vhcell.systems_noise import assay_noise, interpolate, technical_variance
from vhcell.systems_observer import sensor_prediction

PLAN = 'e342ac00d34cb5be7bf211b4bee130cb131ebd3739e1c5fcfe6df4c696ba82fc'
REFERENCE = '19cd2e061e296d7ee086fcedbe9d7abbec77db2fb726546931b82167cbb38eb9'
FILES = ('docs/systems_manchester_controls_plan.md','scripts/systems_manchester_controls.py',
         'tests/test_systems_manchester_controls.py','scripts/systems_noise_issue.py',
         'scripts/systems_egf_reference.py','scripts/systems_transfer_issue.py',
         'scripts/systems_anchor_issue.py','scripts/systems_observer_issue.py',
         'src/vhcell/systems_noise.py','src/vhcell/systems_observer.py',
         'src/vhcell/systems_mixture.py','scripts/systems_cell_issue.py')
K,ST,EX = 'GSE69822','GSE33538','GSE53405'
EXTERNAL = 'E-MTAB-9881'
QUERY = np.array([30,90,180],dtype=np.int64)
GROUPS = {'kiselev':[K],'st':[ST],'exon':[EX],'weizmann':[ST,EX],'pooled':[K,ST,EX]}
DIRECTIONS = {'to_kiselev':([ST,EX],[K]),'to_weizmann':([K],[ST,EX])}
NAMES = tuple('ref_'+group+'_'+variant for group in GROUPS for variant in (
    'linear','scaled','kinetic','nonnull','scaled_kinetic','scaled_nonnull'))
NAMES += tuple('ref_'+name for name in ('noise_kiselev','noise_weizmann','noise_pooled','noise_scaled',
    'observer','observer_plain','observer_anchor','observer_plain_anchor','kinetic_anchor','nonnull_anchor'))
NAMES += tuple('ref_'+direction+'_'+key for direction in DIRECTIONS
               for key in ('median','no_anchor','trees','ridge'))


def access(source,extra,reference,raw_root,folder):
    """Allow known source paths and the single new issue file, never a Manchester observation."""
    allowed = {os.path.abspath(source/'score_only'/(k+'.npz')) for k in LABELS}
    allowed.add(os.path.abspath(extra/'score_only/GSE14987.npz'))
    allowed.add(os.path.abspath(raw_root/'matched/GSE69822/GSE69822_RNA-Seq_Raw_Counts.txt.gz'))
    allowed.update(os.path.abspath(reference/'tables'/(k+'.npz')) for k in ('GPL6244','GPL5188_MU','RNAseq'))
    allowed.add(os.path.abspath(reference/'SHA256SUMS'))
    output = os.path.abspath(folder/'Manchester'/(EXTERNAL+'.npz'))
    logged = set()

    def audit(event,args):
        if event!='open' or not isinstance(args[0],(bytes,str)):
            return
        path = os.path.abspath(os.fsdecode(args[0]))
        if path==output:
            return
        protected = ('/score_only/','2026-11-19-gupta-nuclear/','systems-manchester/',
                     'E-MTAB-9881','E-MTAB-5370','GSE69822_RNA-Seq_Raw_Counts.txt.gz')
        if (any(term in path for term in protected) or path.startswith(os.path.abspath(reference)+'/')
                or path.startswith(os.path.abspath(extra)+'/')):
            if path not in allowed:
                raise PermissionError('Blocked ineligible measurement')
            if path not in logged:
                logged.add(path)
                print('Measurement input',path,flush=True)
    return audit


def _center(y, fit):
    means = [np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0. for col in y[fit].T]
    return y-np.asarray(means)


def _noise(keys,centered,errors,gains,half,scale):
    """Use 604's no-native kernel on one or both training programs."""
    clocks = np.concatenate([centered[key][1] for key in keys])
    labels = np.concatenate([np.full(len(centered[key][1]),i) for i,key in enumerate(keys)])
    y = np.empty((len(half),len(clocks)))
    covariance = np.zeros((len(half),len(clocks),len(clocks)))
    for i,key in enumerate(keys):
        keep = labels==i
        gain = gains[key][:,None] if scale else np.ones((len(half),1))
        y[:,keep] = centered[key][2]/gain
        covariance[np.ix_(np.arange(len(half)),keep,keep)] = errors[key]/gain[:,:,None]**2
    kernel = systems_noise._kernel(clocks,half,np.zeros_like(y))
    shared = (.5,) if len(keys)==1 else (0.,.5,.95)
    typical,_ = systems_noise._infer(y,kernel,covariance,labels,shared)
    return interpolate(typical,clocks,QUERY)


def conventional(training,gains,half,anchor,technical):
    genes = training[K][0]
    n = len(genes)
    fit = np.ones(n,dtype=bool)
    centered,scaled,errors = {},{},{}
    for key,(_,t,y) in training.items():
        relative = _center(y,fit)
        centered[key] = (genes,t,relative)
        scaled[key] = (genes,t,relative/gains[key][:,None])
        errors[key] = assay_noise(t,relative,technical if key==K else None)
    auxiliary_y = _center(anchor[:,None],fit)
    rates = dict(zip(genes,half))

    def kinetic(blocks,null):
        return systems_mixture.predict(rates,blocks,genes,QUERY,use_null=null)

    out = {}
    for group,keys in GROUPS.items():
        prefix = 'ref_'+group+'_'
        for key,collection in [('linear',training),('scaled',scaled)]:
            curves = [interpolate(collection[k][2],collection[k][1],QUERY) for k in keys]
            out[prefix+key] = (.5*curves[0]+.25*(curves[1]+curves[2])
                               if group=='pooled' else np.mean(curves,axis=0))
        for kind,collection in [('',training),('scaled_',scaled)]:
            blocks = [collection[k] for k in keys]
            out[prefix+kind+'kinetic'] = kinetic(blocks,True)
            out[prefix+kind+'nonnull'] = kinetic(blocks,False)
    for group in ('kiselev','weizmann','pooled','scaled'):
        keys = GROUPS['pooled'] if group=='scaled' else GROUPS[group]
        out['ref_noise_'+group] = _noise(keys,centered,errors,gains,half,group=='scaled')

    keys = GROUPS['pooled']
    curves = [centered[k] for k in keys]
    noise = [errors[k] for k in keys]
    platform = [gains[k] for k in keys]
    for suffix in ('','_anchor'):
        if suffix:
            curves.append((genes,np.array([120]),auxiliary_y))
            noise.append(np.full((n,1,1),.16**2))
            platform.append(np.full(n,.6))
        for label,mode in [('', 'observer'),('_plain','kinetic')]:
            out['ref_observer'+label+suffix] = sensor_prediction(
                curves,noise,half,QUERY,platform,np.ones(n),mode)
    augmented = [scaled[k] for k in keys]+[(genes,np.array([120]),auxiliary_y/.6)]
    out['ref_kinetic_anchor'] = kinetic(augmented,True)
    out['ref_nonnull_anchor'] = kinetic(augmented,False)
    return out


def groups(n):
    split = np.empty(n,dtype=int)
    split[np.random.default_rng(623).permutation(n)] = np.arange(n)%2
    return split


def examples(training,gains,half,anchor,technical,fit,predictors,labels):
    """Construct gene by time cases. Label programs supply no predictor columns."""
    if set(predictors)&set(labels):
        raise ValueError('Overlap in regression directions')
    shape = (len(half),len(QUERY))
    columns = [np.broadcast_to(QUERY,shape),np.broadcast_to(np.log(half[:,None]),shape)]
    def fixed(vector):
        columns.append(np.broadcast_to(vector[:,None],shape))

    current = []
    for key in predictors:
        _,t,y = training[key]
        adjusted = _center(y,fit)/gains[key][:,None]
        for col in adjusted.T:
            fixed(np.nan_to_num(col))
            fixed(~np.isfinite(col))
        fixed(gains[key])
        fixed(np.isfinite(y).sum(axis=1))
        before,now,after = (interpolate(adjusted,t,scale*QUERY) for scale in (.5,1.,2.))
        columns.extend((before,now,after,now-before,after-now,abs(now),before*now,now*after))
        current.append(now)
        if key==K:
            for col in np.sqrt(technical).T:
                fixed(col)

    # Last five columns are deliberately contiguous for the complete no-anchor ablation.
    adjusted = np.nan_to_num(_center(anchor[:,None],fit)[:,0])/.6
    fixed(adjusted)
    fixed(np.isfinite(anchor))
    fixed(abs(adjusted))
    columns.extend((adjusted[:,None]*np.mean(current,axis=0),abs(adjusted[:,None]-np.mean(current,axis=0))))
    target = np.zeros(shape)
    count = np.zeros(len(half))
    for key in labels:
        _,t,y = training[key]
        target += interpolate(_center(y,fit)/gains[key][:,None],t,QUERY)
        count += np.isfinite(y).any(axis=1)
    target /= np.where(count>0,count,np.nan)[:,None]
    return np.stack(columns,axis=2),target


def regression(training,gains,half,anchor,technical):
    n = len(half)
    split = groups(n)
    out = {}
    for direction,(predictors,labels) in DIRECTIONS.items():
        for group in range(2):
            fit = split!=group
            features,outcome = examples(training,gains,half,anchor,technical,fit,predictors,labels)
            keep = fit[:,None] & np.isfinite(outcome)
            x,y = features[keep],outcome[keep]
            query = features[~fit].reshape(-1,features.shape[2])
            if not len(y):
                raise ValueError('No eligible source labels')

            def save(key,values):
                name = 'ref_'+direction+'_'+key
                if name not in out:
                    out[name] = np.full((n,len(QUERY)),np.nan)
                out[name][~fit] = values.reshape((~fit).sum(),len(QUERY))

            for key,columns in [('median',slice(None)),('no_anchor',slice(-5))]:
                tree = HistGradientBoostingRegressor(
                    loss='absolute_error',max_iter=96,learning_rate=.05,max_leaf_nodes=12,
                    min_samples_leaf=64,l2_regularization=1.,max_bins=128,early_stopping=False,random_state=623)
                tree.fit(x[:,columns],y)
                save(key,tree.predict(query[:,columns]))
            forest = ExtraTreesRegressor(n_estimators=128,max_depth=12,min_samples_leaf=24,
                                          max_features=.7,n_jobs=1,random_state=623)
            forest.fit(x,y)
            save('trees',forest.predict(query))
            scaler = StandardScaler().fit(x)
            regression_model = Ridge(alpha=.01*len(y),solver='cholesky').fit(scaler.transform(x),y)
            save('ridge',regression_model.predict(scaler.transform(query)))
    return out


def predict(training,gains,half,anchor,technical):
    n = len(half)
    if (set(training)!=set(LABELS) or set(gains)!=set(LABELS) or anchor.shape!=(n,)
            or np.isinf(anchor).any() or technical.shape!=(n,1+len(training[K][1])) or
            not np.isfinite(technical).all() or np.any(technical<0) or not np.isfinite(half).all()
            or np.any(half<=0) or len(set(training[K][0]))!=n):
        raise ValueError('Invalid input roles or biological panel')
    for key,(genes,t,y) in training.items():
        if (not np.array_equal(genes,training[K][0]) or len(genes)!=n or y.shape!=(n,len(t))
                or np.isinf(y).any() or np.any(np.diff(t)<=0) or min(t)<=0 or not np.isfinite(t).all()
                or gains[key].shape!=(n,) or not np.isfinite(gains[key]).all() or np.any(gains[key]<=0)):
            raise ValueError('Invalid training assay')
    out = conventional(training,gains,half,anchor,technical)
    out.update(regression(training,gains,half,anchor,technical))
    if tuple(out)!=NAMES or not all(v.shape==(n,3) and np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError('Incomplete control bank')
    return out


def issue(folder,cell,source,extra,reference,raw_root):
    code = {name:digest(REPO/name) for name in FILES}
    if code[FILES[0]]!=PLAN:
        raise ValueError('Unexpected plan')
    design,hashes = load_design(source,RNA)
    if {key:entry['lab'] for key,entry in design.items()}!=LABELS:
        raise ValueError('Unexpected source programs')
    genes,half = roster(cell,design)
    maps,_ = instrument_maps(reference_tables(reference,REFERENCE),genes)
    gains = {key:entry['local'] for key,entry in maps.items()}
    train = sorted(LABELS)
    training = {key:aligned(*assay(source,key,design[key],hashes),genes) for key in train}
    anchor,metadata = auxiliary(extra,genes)
    # This requests the same Kiselev WT training input used by 604 for the array holdout.
    counts = source_counts(source,raw_root,genes,'Weizmann')
    validate_counts(*counts,training[K][2])
    curves = predict(training,gains,half,anchor,technical_variance(*counts))
    if any(digest(REPO/key)!=pin for key,pin in code.items()):
        raise ValueError('Program changed during estimation')
    dest = folder/'Manchester'
    dest.mkdir()
    path = dest/(EXTERNAL+'.npz')
    values = np.stack(list(curves.values()))
    with path.open('xb') as f:
        np.savez_compressed(f,genes=genes,minutes=QUERY,names=NAMES,predictions=values)
    with np.load(path,allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['predictions'],values)
        np.testing.assert_array_equal(archive['genes'],genes)
        np.testing.assert_array_equal(archive['minutes'],QUERY)
        np.testing.assert_array_equal(archive['names'],NAMES)
    record = dict(receiver='Manchester',sources=train,held=[EXTERNAL],input=RNA,design=hashes['design.json'],
                  code=code,upstream=PRIOR,models=NAMES,outputs={EXTERNAL:digest(path)},auxiliary=metadata,
                  references=REFERENCE,nominee=None,count_source=K,python=platform.python_version(),
                  scipy=scipy.__version__,sklearn=sklearn.__version__,numpy=np.__version__)
    with (dest/'issued.json').open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
    print(len(NAMES),len(genes),digest(path),digest(dest/'issued.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','cell','source','extra','reference','raw_root'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    sys.addaudithook(access(args.source,args.extra,args.reference,args.raw_root,args.folder))
    issue(**vars(args))
