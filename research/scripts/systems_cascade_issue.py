"""Issue conserved-response trajectories under historical program exclusions."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from scripts.systems_anchor_issue import auxiliary, roster
from scripts.systems_noise_issue import (LABELS, PRIOR, RNA, REPO, aligned, assay, digest,
    load_design, source_counts, split_labs, validate_counts)
from scripts.systems_observer_issue import instrument_maps, reference_tables
from vhcell.systems_cascade import shapes, prior, estimate
from vhcell.systems_noise import assay_noise, interpolate, technical_variance
from vhcell.systems_observer import sensor_prediction

PLAN = 'baac91bd596160fbc78c8ae0cde63e44fdce04404db195bc9be15c3bdce01f7e'
REFERENCE = '19cd2e061e296d7ee086fcedbe9d7abbec77db2fb726546931b82167cbb38eb9'
EXTERNAL = 'E-MTAB-9881'
FILES = ('docs/repeat_systems_cascade_plan.md','scripts/systems_cascade_issue.py',
         'src/vhcell/systems_cascade.py','tests/test_systems_cascade.py',
         'tests/test_systems_cascade_issue.py','scripts/systems_noise_issue.py',
         'scripts/systems_egf_reference.py','scripts/systems_transfer_issue.py',
         'scripts/systems_anchor_issue.py','scripts/systems_observer_issue.py',
         'src/vhcell/systems_noise.py','src/vhcell/systems_observer.py',
         'src/vhcell/systems_mixture.py','scripts/systems_cell_issue.py')


def split(receiver):
    if receiver=='Manchester':
        return sorted(LABELS),[EXTERNAL]
    return split_labs(receiver,LABELS)


def access(source,extra,receiver):
    """Audit known assay paths. Never authorize the Manchester reference."""
    train,_ = split(receiver)
    allowed = {os.path.abspath(source/'score_only'/(k+'.npz')) for k in train}
    allowed.add(os.path.abspath(extra/'score_only/GSE14987.npz'))
    logged = set()

    def audit(event,args):
        if event!='open' or not isinstance(args[0],(bytes,str)):
            return
        path = os.path.abspath(os.fsdecode(args[0]))
        counts = path.endswith('GSE69822_RNA-Seq_Raw_Counts.txt.gz')
        if '/score_only/' in path or counts:
            if path not in allowed and not (counts and 'GSE69822' in train and '/score_only/' not in path):
                raise PermissionError('Blocked ineligible measurement')
            if path not in logged:
                logged.add(path)
                print('Measurement input',path,flush=True)
    return audit


def validate_clocks(genes,rows):
    lookup = {row['gene']:row for row in rows}
    if not set(genes)<=lookup.keys() or len(set(genes))!=len(genes):
        raise ValueError('Incomplete kinetic annotation')
    return tuple(np.array([float(lookup[g][k]) for g in genes]) for k in ('delay_min','rna_half_min'))


def combine(training,anchor,mode):
    """Separate assay measurement error and program effects in the latent coordinates."""
    n = len(anchor)
    blocks = list(training)
    if mode!='no_anchor':
        gain = {'low':.4,'high':1.}.get(mode,.6)
        blocks.append((np.array([120]),anchor[:,None],np.full((n,1,1),.16**2),
                       np.full(n,gain),'Wolfer'))
    times = np.concatenate([t for t,*_ in blocks])
    y = np.empty((n,len(times)))
    error = np.zeros((n,len(times),len(times)))
    groups,ids = {},[]
    for i,(t,v,cov,gain,lab) in enumerate(blocks):
        if mode=='identity':
            gain = np.ones(n)
        pos = slice(len(ids),len(ids)+len(t))
        y[:,pos] = v/gain[:,None]
        error[:,pos,pos] = cov/gain[:,None,None]**2
        ids.extend([groups.setdefault(lab,len(groups)) if mode=='paired' else i]*len(t))
    return times,y,error,np.array(ids)


def controls(training,original,anchor,query):
    raw,scaled = [],[]
    for (t,v,_,gain,_),values in zip(training,original,strict=True):
        raw.append(interpolate(values,t,query))
        scaled.append(interpolate(v/gain[:,None],t,query))
    linear = np.mean(raw,axis=0)
    latent = np.mean(scaled,axis=0)
    reference = np.nan_to_num(anchor[:,None])/.6*(query>0)
    return dict(cascade_zero=np.zeros_like(linear),cascade_linear=linear,
                cascade_half=linear*.5,cascade_calibrated=latent,cascade_anchor=reference,
                cascade_blend=.5*(latent+reference))


def predictions(training,queries,half,delay,history,maps,technical,anchor):
    query = np.unique(np.concatenate(list(queries.values())))
    centered = []
    for key,(_,times,y) in training.items():
        v = y-np.nanmedian(y,axis=0)
        error = assay_noise(times,v,technical if key=='GSE69822' else None)
        centered.append((times,v,error,maps[key]['local'],LABELS[key]))
    anchor = anchor-np.nanmedian(anchor)
    arms = controls(centered,[v for _,_,v in training.values()],anchor,query)
    labs = sorted({item[-1] for item in centered})
    for label,mode in [('empirical','observer'),('kinetic','kinetic')]:
        curves = []
        for lab in labs:
            group = [item for item in centered if item[-1]==lab]
            curve = sensor_prediction([(None,t,v) for t,v,*_ in group],
                        [b[2] for b in group],half,query,[b[3] for b in group],np.ones(len(half)),mode)
            curves.append(curve)
            if len(labs)>1:
                arms['cascade_'+label+'_'+lab] = curve
        arms['cascade_'+label] = np.mean(curves,axis=0)
    # The anchor occupies the last training position. The no-anchor intervention
    # only removes it and keeps all shared and query trajectory coordinates intact.
    times = np.r_[combine(centered,anchor,'cascade')[0],query]
    base = shapes(history,times,delay,half)
    for mode in ('smooth','synthesis','common','shuffled','no_anchor','low','high',
                 'identity','paired','shared','cascade'):
        t,y,error,experiment = combine(centered,anchor,mode)
        positions = np.r_[np.arange(len(t)),np.arange(len(times)-len(query),len(times))]
        np.testing.assert_array_equal(times[positions],np.r_[t,query])
        x = base
        if mode=='common':
            x = shapes(history,times,np.full(len(half),10.),np.full(len(half),240.))
        if mode=='shuffled':
            x = base[np.random.default_rng(1621).permutation(len(half))]
        covariance = prior(x[:,positions],times[positions],mode)
        shares = (1.,) if mode=='shared' else (0.,.55,.95)
        median,mean = estimate(y,error,covariance,experiment,shares)
        if mode=='cascade':
            arms['cascade_mean'] = mean
            arms['cascade'] = median
        else:
            arms['cascade_'+mode] = median
    raw = {'cascade_zero','cascade_linear','cascade_half','cascade_identity'}
    output = {}
    for key,q in queries.items():
        gain = maps[key]['local'][:,None]
        output[key] = {k:v[:,np.searchsorted(query,q)]*(1 if k in raw else gain) for k,v in arms.items()}
    return output


def issue(folder,cell,source,extra,reference,receiver,raw_root=None):
    train,held = split(receiver)
    if ('GSE69822' in train)!=(raw_root is not None):
        raise ValueError('Unexpected count permission')
    code = {k:digest(REPO/k) for k in FILES}
    if code[FILES[0]]!=PLAN:
        raise ValueError('Protocol mismatch')
    design,hashes = load_design(source,RNA)
    if {k:v['lab'] for k,v in design.items()}!=LABELS:
        raise ValueError('Changed laboratory assignments')
    genes,half = roster(cell,design)
    with (cell/'issued/kinetics.csv').open() as f:
        delay,registered = validate_clocks(genes,csv.DictReader(f))
    np.testing.assert_array_equal(registered,half)
    driver = cell/'issued/drivers.json'
    if digest(driver)!=json.loads((cell/'issued/issued.json').read_bytes())['files'][driver.name]:
        raise ValueError('Signal histories changed')
    history = np.asarray(json.loads(driver.read_bytes())['standard'])
    maps,_ = instrument_maps(reference_tables(reference,REFERENCE),genes)
    maps[EXTERNAL] = {'local':np.ones(len(genes))}
    training = {k:aligned(*assay(source,k,design[k],hashes),genes) for k in train}
    query = {k:np.asarray([30,90,180] if k==EXTERNAL else design[k]['minutes']) for k in held}
    anchor,metadata = auxiliary(extra,genes)
    technical = None
    if 'GSE69822' in train:
        # Both eligible forecasts reuse exactly the GSE69822 training block of
        # study 604's Weizmann split. The recipient here is recorded separately.
        counts = source_counts(source,raw_root,genes,'Weizmann')
        validate_counts(*counts,training['GSE69822'][2])
        technical = technical_variance(*counts)
    curves = predictions(training,query,half,delay,history,maps,technical,anchor)
    dest = folder/receiver
    dest.mkdir()
    outputs = {}
    labels = list(curves[held[0]])
    for k,t in query.items():
        values = np.stack(list(curves[k].values()))
        if (list(curves[k])!=labels or values.shape!=(len(labels),len(genes),len(t))
                or not np.isfinite(values).all()):
            raise ArithmeticError('Invalid forecast')
        path = dest/(k+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,genes=genes,minutes=t,names=labels,predictions=values)
        with np.load(path) as check:
            np.testing.assert_array_equal(values,check['predictions'])
        outputs[k] = digest(path)
    if any(digest(REPO/k)!=v for k,v in code.items()):
        raise ValueError('Implementation changed during run')
    receipt = dict(receiver=receiver,sources=train,held=held,input=RNA,design=hashes['design.json'],
                   code=code,upstream=PRIOR,models=labels,outputs=outputs,auxiliary=metadata,
                   references=REFERENCE,nominee='cascade',count_source='GSE69822' if raw_root else None)
    with (dest/'issued.json').open('x') as out:
        json.dump(receipt,out,indent=2,allow_nan=False)
    print(receiver,len(genes),len(labels),digest(dest/'issued.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','cell','source','extra','reference'):
        parser.add_argument(key,type=Path)
    parser.add_argument('receiver',choices=('Kiselev','Weizmann','Manchester'))
    parser.add_argument('--raw-root',type=Path)
    args = parser.parse_args()
    sys.addaudithook(access(args.source,args.extra,args.receiver))
    issue(**vars(args))
