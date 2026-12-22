"""Evaluate continuation and within-participant rank features on four prior studies."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_pooled_learning import adapted, new_model, sparse
from scripts.repeat_slope import FIT_SHA, packets
from scripts.repeat_sparse_calibration import columns, correct, fit, forecasts, grams, networks
from scripts.repeat_sparse_evaluate import MODES, arrays
from scripts.repeat_sparse_score import extend
from scripts.repeat_surface_confirmation import ordered_loss
from scripts.repeat_surface_score import envelope


SITES = ('Newcastle','MGB','Chongqing','HCC')
DESIGNS = {'refit':31,'continued_refit':34,'pooled':40}


def load(folder,*,benchmarks=True):
    original,hashes = networks(folder,benchmarks=benchmarks)
    models = {}
    for mode in MODES:
        path = folder/(mode+'_pooled.pt')
        digest = sha256(path.read_bytes()).hexdigest()
        if path.with_suffix('.sha256').read_text().split()!=[digest,path.name]:
            raise ValueError('Different pooled checkpoint')
        hashes[path.stem] = digest
        states = torch.load(path,weights_only=True,map_location='cpu')
        for branch in ('continued','pooled'):
            model = new_model()
            if branch=='pooled':
                model = adapted(model)
            model.load_state_dict(states[branch])
            key = 'continued' if branch=='continued' else 'contextual'
            models[mode+'_'+key] = model.eval()
    return (original,models),hashes


@torch.inference_mode()
def additional(models,sample):
    ref,q = arrays(sample)
    field = {k:sparse(net,ref,q)[0].numpy() for k,net in models.items()}
    for key in ('continued','contextual'):
        field[key] = (field['stable_'+key]+field['spectrum_'+key])/2
    return field


def augment(base,original,field):
    terms = original.copy()
    for name,left,right in [('continuation','continued','student'),
                            ('pooled_effect','contextual','continued'),
                            ('pooled_shift','stable_contextual','spectrum_contextual')]:
        delta = field[left]-field[right]
        terms[name] = delta
        terms[name+'_mean'] = np.broadcast_to(delta.mean(0),base.shape)
        terms[name+'_shape'] = delta*(2*base-1)
    return terms


def design(models,sample):
    original,extra = models
    field,ref,errors = forecasts(original,sample)
    base,terms = columns(field,sample,ref,errors)
    field.update(additional(extra,sample))
    return field,base,augment(base,terms,field)


def estimate(names,groups):
    if set(groups)!=set(SITES) or len(names)!=40 or len(set(names))!=40:
        raise ValueError('Require all four historical sites and 40 ordered features')
    def calibrate(omit):
        estimates = {}
        for label,n in DESIGNS.items():
            # The last row/column contains the outcome residual in every fit.
            indices = [*range(n),-1]
            subset = {k:np.asarray(v)[:,:,indices][:,:,:,indices] for k,v in groups.items() if k!=omit}
            estimates[label] = fit(names[:n],subset)
        return estimates
    return dict(names=names,deploy=calibrate(None),omitted={k:calibrate(k) for k in SITES})


def previous(prior,site):
    return prior['omitted'][site] if site in ('Newcastle','MGB') else prior['deploy']


def predict(field,base,terms,prior,estimates,*,benchmarks=True):
    output = field.copy() if benchmarks else {}
    if benchmarks:
        output['sparse'] = correct(base,{name:terms[name] for name in prior},prior)
    for label,n in DESIGNS.items():
        if benchmarks or label=='pooled':
            subset = dict(list(terms.items())[:n])
            output[label] = correct(base,subset,estimates[label])
    return output


def summary(names,losses):
    methods,expanded = extend(names,losses)
    # The preceding expansion shares the earlier scoring geometry, with a different nominee.
    methods[-1] = names[-1]
    if len(set(methods))!=len(methods):
        raise ValueError('Duplicated method')
    def compare(matrix,labels,detailed=False):
        return envelope(matrix,labels,len(labels)-1,draws=16384,seed=4214,detailed=detailed,
                        two_sites=True,alpha=.05/(214*215))
    tests = [('contextual','continued'),('stable_contextual','stable_continued'),
             ('spectrum_contextual','spectrum_continued'),('continued','observed'),
             ('pooled','sparse'),('pooled','refit'),('pooled','continued_refit')]
    # ordered_loss places every pair before the last (nominated) individual.
    singles = np.c_[losses[:,:len(names)-1],losses[:,-1]]
    pairs = {a+'_vs_'+b:compare(singles[:,[names.index(b),names.index(a)]],[b,a]) for a,b in tests}
    for label,record in pairs.items():
        if label.startswith('pooled_vs_') and abs(record['loss']-expanded[:,-1].mean())>1e-12:
            raise ValueError('Mismatched candidate score')
    return dict(methods=methods,scores=expanded.tolist(),primary=compare(expanded,methods,True),pairs=pairs)


def history(archive):
    for stage in ('population','antibody'):
        yield from packets(archive/('2026-12-14-panel-'+stage),stage)


def train(folder,archive):
    models,hashes = load(folder)
    path = Path('results/repeat_sparse_fit.json')
    if sha256(path.read_bytes()).hexdigest()!=FIT_SHA:
        raise ValueError('Unexpected previous fit')
    prior = json.loads(path.read_bytes())
    if not prior['hashes'].items()<=hashes.items():
        raise ValueError('Unexpected previous networks')
    groups = {k:[] for k in SITES}
    donors = {k:[] for k in SITES}
    names = methods = None
    for site,key,sample,y in history(archive):
        field,base,terms = design(models,sample)
        if names is None:
            names = list(terms)
        if list(terms)!=names or names[:31]!=prior['names']:
            raise ValueError('Unexpected term order')
        donors[site].append(key)
        groups[site].append(grams(base,terms,y))
        print(site,len(groups[site]),'fit',flush=True)
    spec = estimate(names,groups)
    moments = folder/'moments.npz'
    if not moments.exists():
        np.savez_compressed(moments,**groups)
    with np.load(moments) as saved:
        for site in SITES:
            np.testing.assert_array_equal(saved[site],groups[site])
    scores = {k:[] for k in SITES}
    for site,key,sample,y in history(archive):
        j = len(scores[site])
        if donors[site][j]!=key:
            raise ValueError('Changed historical order')
        field,base,terms = design(models,sample)
        np.testing.assert_array_equal(grams(base,terms,y),groups[site][j])
        output = predict(field,base,terms,previous(prior,site),spec['omitted'][site])
        if methods is None:
            methods = list(output)
        if list(output)!=methods:
            raise ValueError('Changed models')
        scores[site].append(ordered_loss(np.stack(list(output.values())),y))
        print(site,j+1,'score',flush=True)
    diagnostics = {k:dict(donors=donors[k],**summary(methods,np.asarray(scores[k]))) for k in SITES}
    spec.update(methods=methods,hashes=hashes,prior=prior['deploy'],moments=sha256(moments.read_bytes()).hexdigest())
    return spec,diagnostics


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('archive',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('diagnostics',type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    spec,report = train(args.folder,args.archive)
    outputs = [(args.output,(json.dumps(spec,indent=2,allow_nan=False)+'\n').encode()),
               (args.diagnostics,gzip.compress(json.dumps(report,allow_nan=False).encode(),mtime=0))]
    for path,raw in outputs:
        if path.exists() and path.read_bytes()!=raw:
            raise ValueError('Different stored fit')
        if not path.exists():
            path.write_bytes(raw)
