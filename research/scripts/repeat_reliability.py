"""Calibrate small-reference mixtures using visible coverage and marker disagreement."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import torch

from scripts import repeat_limited_evaluate as earlier
from scripts.repeat_pooled_fit import history, SITES
from scripts.repeat_sparse_calibration import correct, fit, grams
from scripts.repeat_sparse_score import extend
from scripts.repeat_surface_confirmation import ordered_loss
from scripts.repeat_surface_score import envelope, GRID, WIDTHS

BRANCHES = ('observed','distilled','continued','contextual','relative','anchored')
SIZES = {'stack':12,'shape':21,'reliability':33}


def design(field,ref,query):
    if (ref.shape!=(16,13) or query.ndim!=2 or query.shape[1]!=7 or not len(query)
            or not np.isfinite(ref).all() or not np.isfinite(query).all()
            or ref.min()<0 or query.min()<0):
        raise ValueError('Require 16 complete references and seven measured query counts')
    base = .75*field['anchored'].astype(float)+.25*field['contextual']
    if base.shape!=(len(query),6,64):
        raise ValueError('Query and prediction shapes disagree')
    terms = {k:field[k]-base for k in (m+'_'+b for b in BRANCHES for m in ('stable','spectrum'))}
    location = base*(1-base)
    shape = 2*base-1
    terms.update(location=location,steepness=location*shape,variation=base-base.mean(0))
    for label,delta in [('context',field['contextual']-field['anchored']),
                        ('mode',field['stable_anchored']-field['spectrum_anchored']),
                        ('head',field['stable_relative']-field['stable_anchored'])]:
        terms[label+'_marginal'] = np.broadcast_to(delta.mean(0,dtype=float),base.shape)
        terms[label+'_shape'] = delta*shape

    # Only the seven visible measurements contribute to distance and CD3 coverage.
    log = np.log1p(np.vstack((ref[:,:7],query)).astype(float))
    z = (log-log.mean(0))/log.std(0).clip(.23)
    nearest = cdist(z[16:],z[:16]).min(1)[:,None,None]
    high = log[:,0]>np.median(log[:,0])
    mismatch = abs(high[16:].mean()-high[:16].mean())
    empirical = np.mean(ref[:,7:,None]<=GRID[:-1],axis=0)
    difference = empirical-base.mean(0)
    terms['reference'] = np.broadcast_to(difference,base.shape)
    terms['reference_location'] = location*(difference@WIDTHS)[...,None]
    terms['reference_shape'] = difference*shape
    for name,value in [('far',np.minimum(nearest/3,2)),('cd3',mismatch),
                       ('shift',np.sqrt(np.square(difference)@WIDTHS)[...,None])]:
        terms[name+'_location'] = location*value
        terms[name+'_context'] = terms['stable_contextual']*value
        terms[name+'_mode'] = (terms['stable_anchored']-terms['spectrum_anchored'])*value
    return base,terms


def estimate(names,groups):
    if set(groups)!=set(SITES) or len(names)!=SIZES['reliability'] or len(set(names))!=len(names):
        raise ValueError('Missing historical sites or incorrect term set')
    def calibrate(omit):
        versions = {}
        for label,n in SIZES.items():
            cols = [*range(n),-1]
            subset = {k:np.asarray(group)[:,:,cols][:,:,:,cols] for k,group in groups.items() if k!=omit}
            versions[label] = fit(names[:n],subset)
        return versions
    return dict(names=names,deploy=calibrate(None),omitted={s:calibrate(s) for s in SITES})


def predict(base,terms,weights):
    forecasts = {'starting_short':base.astype('float32')}
    for label,n in SIZES.items():
        subset = dict(list(terms.items())[:n])
        forecasts[label] = correct(base,subset,weights[label])
    return forecasts


def summarize(names,losses,draws=16384):
    if names[-1]!='reliability' or len(names)!=len(set(names)):
        raise ValueError('Invalid nominated model or duplicates')
    methods,expanded = extend(names,losses)
    methods[-1] = names[-1]
    direct = {}
    for other in ('limited','anchored','starting_short','stack','shape'):
        pair = [other,names[-1]]
        direct[other] = envelope(expanded[:,[methods.index(k) for k in pair]],pair,1,
                                 draws=draws,seed=16129,two_sites=True)
    primary = envelope(expanded,methods,len(methods)-1,draws=draws,seed=16129,
                       detailed=True,two_sites=True)
    return dict(methods=methods,scores=expanded.tolist(),primary=primary,direct=direct)


def historical_inputs(models,archive):
    original,extra = models[0]
    students = {**original[1],**extra}
    for site,key,sample,y in history(archive):
        def draw(part,q):
            field = earlier.predict(students,models[1],part,q)
            return field,*design(field,part[0].numpy(),q[0].numpy())
        yield site,key,(draw(part,q) for part,q in earlier.splits(sample)),y


def train(models,archive):
    groups = {site:[] for site in SITES}
    donors = {site:[] for site in SITES}
    names = None
    for site,key,draws,y in historical_inputs(models,archive):
        moments = []
        for _,base,terms in draws:
            if names is None:
                names = list(terms)
            if list(terms)!=names:
                raise ValueError('Inconsistent feature order')
            moments.append(grams(base,terms,y))
        if len(moments)!=8:
            raise ValueError('Missing reference draw')
        groups[site].append(np.mean(moments,0))
        donors[site].append(key)
        print('fit',site,len(donors[site]),flush=True)
    return dict(**estimate(names,groups),donors=donors,hashes=models[2])


def evaluate(models,archive,spec,reference):
    if models[2]!=spec['hashes'] or models[2]!=reference['hashes']:
        raise ValueError('Checkpoint mismatch')
    losses = {site:[] for site in SITES}
    names = None
    for site,key,draws,y in historical_inputs(models,archive):
        i = len(losses[site])
        if key!=spec['donors'][site][i] or key!=reference['sites'][site]['donors'][i]:
            raise ValueError('Donor mismatch')
        blocks = []
        for field,base,terms in draws:
            if list(terms)!=spec['names'] or list(field)!=reference['individuals']:
                raise ValueError('Feature or method mismatch')
            field.update(predict(base,terms,spec['omitted'][site]))
            if names is None:
                names = list(field)
            if list(field)!=names:
                raise ValueError('Different model order')
            blocks.append(ordered_loss(np.stack(list(field.values())),y))
        if len(blocks)!=8:
            raise ValueError('Missing reference draw')
        losses[site].append(np.mean(blocks,0))
        print('score',site,i+1,flush=True)
    records = {}
    for site,rows in losses.items():
        rec = summarize(names,np.stack(rows))
        # Verify the original 652 scores by name, including all mixtures.
        cols = [rec['methods'].index(k) for k in reference['methods']]
        np.testing.assert_allclose(np.array(rec['scores'])[:,cols],reference['sites'][site]['scores'],
                                   rtol=0,atol=2.e-8)
        records[site] = dict(donors=spec['donors'][site],**rec)
    return records


def write(path,raw):
    if not path.exists():
        path.write_bytes(raw)
    if path.read_bytes()!=raw:
        raise ValueError('Different previous run')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('pooled',type=Path)
    cli.add_argument('archive',type=Path)
    cli.add_argument('fit',type=Path)
    cli.add_argument('scores',type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    models = earlier.load(args.folder,args.pooled)
    previous = Path('results/repeat_limited_transfer.json.gz')
    receipt = json.loads(Path('results/repeat_limited_recovery.json').read_bytes())
    if sha256(previous.read_bytes()).hexdigest()!=receipt['outputs_sha256'][str(previous)]:
        raise ValueError('Earlier scores changed')
    with gzip.open(previous) as stream:
        reference = json.load(stream)
    spec = train(models,args.archive)
    write(args.fit,(json.dumps(spec,indent=2,allow_nan=False)+'\n').encode())
    scores = evaluate(models,args.archive,spec,reference)
    write(args.scores,gzip.compress(json.dumps(scores,allow_nan=False).encode(),mtime=0))
    print('Verified prior scores and completed reliability study')
