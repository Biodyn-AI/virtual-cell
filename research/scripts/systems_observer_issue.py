"""Issue externally calibrated forecasts in a process with only the training assays."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.systems_cell_issue import REPO, digest
from scripts.systems_noise_issue import (ADAPTATION, LABELS, PRIOR, RNA, aligned, assay, load_design,
                                         mechanistic_inputs, source_counts, split_labs, validate_counts)
from vhcell import systems_mixture, systems_noise
from vhcell.systems_observer import calibrate, sensor_prediction

PLAN = 'd2fd5c95d41116bf083027effd71947948878154fb778425fb3494128db31226'
REFERENCE = ('GPL6244','GPL5188_MU','RNAseq')
FILES = ('docs/repeat_systems_observer_plan.md','src/vhcell/systems_observer.py',
         'scripts/systems_observer_issue.py','tests/test_systems_observer.py',
         'tests/test_systems_observer_issue.py','src/vhcell/systems_noise.py',
         'src/vhcell/systems_mixture.py','scripts/systems_noise_issue.py',
         'scripts/systems_egf_reference.py','scripts/systems_cell_issue.py',
         'scripts/systems_transfer_issue.py','docs/systems_observer_amendment.md')
NAMES = ('sensor_global','sensor_strata','sensor_shuffle','sensor_identity','sensor_half',
         'sensor_three_quarters','sensor_kinetic','sensor_empirical','sensor_common',
         'sensor_low','sensor_high','sensor_no_counts','sensor_linear','sensor_nonnull',
         'sensor_after','observer')


def instrument_maps(samples,genes):
    if set(samples)!=set(REFERENCE):
        raise ValueError('Wrong reference acquisitions')
    estimates,report = {},{}
    for block in REFERENCE[:-1]:
        estimates[block],report[block] = calibrate(samples['RNAseq'],samples[block],genes)
    maps = {'GSE33538':estimates['GPL6244'],'GSE53405':{},'GSE69822':{}}
    for key in ('local','global','strata'):
        maps['GSE53405'][key] = estimates['GPL5188_MU'][key]
        maps['GSE69822'][key] = np.ones(len(genes))
    order = np.random.default_rng(611).permutation(len(genes))
    for k,item in maps.items():
        item['shuffle'] = item['local'][order]
        for name,value in [('identity',1.),('half',.5),('three_quarters',.75)]:
            item[name] = np.full(len(genes),value if k!='GSE69822' else 1.)
    return maps,report


def all_forecasts(training,queries,genes,half,maps,technical,native):
    centered,errors,no_counts = [],[],[]
    for source,(symbols,times,y) in training.items():
        np.testing.assert_array_equal(genes,symbols)
        v = y-np.nanmedian(y,axis=0)
        t = np.asarray(times)
        centered.append((symbols,t,v))
        errors.append(systems_noise.assay_noise(t,v,technical))
        no_counts.append(systems_noise.assay_noise(t,v))
    query = np.unique(np.concatenate(list(queries.values())))
    estimates = {k:{} for k in queries}
    def add(name,prediction,map_key='local'):
        for target,t in queries.items():
            value = prediction[:,np.searchsorted(query,t)]
            estimates[target][name] = maps[target][map_key][:,None]*value

    # Reuse the same latent trajectory for both array platforms at shared clocks.
    for name in NAMES:
        mode = name.removeprefix('sensor_')
        key = mode if mode in maps['GSE69822'] else 'local'
        gains = [maps[k][key] for k in training]
        if mode in ('linear','nonnull'):
            curves = [(g,t,y/s[:,None]) for (g,t,y),s in zip(centered,gains,strict=True)]
            if mode=='linear':
                latent = np.mean([systems_noise.interpolate(y,t,query) for g,t,y in curves],axis=0)
            else:
                latent = systems_mixture.predict(dict(zip(genes,half)),curves,genes,query,use_null=False)
        elif mode=='after':
            original = systems_noise.forecasts(list(training.values()),genes,query,half,native,technical)
            latent = original['noise_eb']/np.mean(gains,axis=0)[:,None]
        else:
            rates = np.full(len(half),240.) if mode=='common' else half
            covariance = no_counts if mode=='no_counts' else errors
            latent = sensor_prediction(centered,covariance,rates,query,gains,np.ones(len(genes)),mode)
        add(name,latent,key)
    return estimates


def reference_tables(folder,pin):
    if digest(folder/'SHA256SUMS')!=pin:
        raise ValueError('Unrecognized reference snapshot')
    rows = (folder/'SHA256SUMS').read_text().splitlines()
    hashes = {k:v for v,k in (r.split('  ',1) for r in rows)}
    samples = {}
    for key in REFERENCE:
        name = 'tables/'+key+'.npz'
        if digest(folder/name)!=hashes[name]:
            raise ValueError('Reference checksum mismatch')
        with np.load(folder/name) as f:
            samples[key] = {k:f[k] for k in ('genes','log2fc','log2_mean','technical_var')}
    return samples


def issue(folder,prior,stable,sources,receiver,reference,pin,raw_root=None):
    if receiver not in LABELS.values() or (receiver=='Kiselev' and raw_root is not None):
        raise ValueError('Ineligible training input')
    code = {name:digest(REPO/name) for name in FILES}
    if code[FILES[0]]!=PLAN or code[FILES[-1]]!='d49c3efc5745e50bade9a5453cd3e4340d58fa02d62e3f6b280dac3b580d93f1':
        raise ValueError('Incorrect plan')
    design,hashes = load_design(sources,RNA)
    if {s:v['lab'] for s,v in design.items()}!=LABELS:
        raise ValueError('Different source programs')
    train,held = split_labs(receiver,LABELS)
    times = np.concatenate([design[k]['minutes'] for k in train])
    genes,half,native = mechanistic_inputs(prior,stable,design,times)
    maps,report = instrument_maps(reference_tables(reference,pin),genes)
    print('Calibration',report,flush=True)
    training = {k:aligned(*assay(sources,k,design[k],hashes),genes) for k in train}
    query = {k:np.asarray(design[k]['minutes']) for k in held}
    counts = source_counts(sources,raw_root,genes,receiver)
    technical = None
    if counts is not None:
        validate_counts(*counts,training['GSE69822'][2])
        technical = systems_noise.technical_variance(*counts)
    curves = all_forecasts(training,query,genes,half,maps,technical,native)
    target = folder/receiver
    target.mkdir()
    with (target/'sensors.npz').open('xb') as f:
        np.savez_compressed(f,genes=genes,**{s+'_'+k:v for s,m in maps.items() for k,v in m.items()})
    outputs = {}
    for k,t in query.items():
        prediction = np.stack([curves[k][name] for name in NAMES])
        if prediction.shape!=(len(NAMES),len(genes),len(t)) or not np.isfinite(prediction).all():
            raise ArithmeticError('Nonfinite or incomplete forecast')
        path = target/(k+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,genes=genes,minutes=t,names=NAMES,predictions=prediction)
        with np.load(path) as check:
            np.testing.assert_array_equal(check['predictions'],prediction)
        outputs[k] = digest(path)
    assert all(digest(REPO/f)==h for f,h in code.items())
    receipt = dict(receiver=receiver,sources=train,held=held,input=RNA,design=hashes['design.json'],
                   code=code,upstream=PRIOR,stable=ADAPTATION,models=NAMES,outputs=outputs,
                   sensors=digest(target/'sensors.npz'),calibration=report,references=pin)
    with (target/'issued.json').open('x') as f:
        json.dump(receipt,f,indent=2,allow_nan=False)
    print(receiver,len(genes),len(NAMES),digest(target/'issued.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','prior','stable','sources'):
        parser.add_argument(key,type=Path)
    parser.add_argument('receiver',choices=('Kiselev','Weizmann'))
    parser.add_argument('reference',type=Path)
    parser.add_argument('pin')
    parser.add_argument('--raw-root',type=Path)
    issue(**vars(parser.parse_args()))
