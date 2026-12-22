"""Freeze a transfer experiment with all assays of one investigator group excluded."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.systems_cell_issue import REPO, digest, read_native
from scripts.systems_cell_bridge import ISSUE
from vhcell import systems_forest, systems_inverse, systems_mixture
from vhcell.systems_regulation import load_evidence

RNA = '00c11f0bd8bb83ad960d0a38616e409b8670a643ce4c7987ba3712071647d772'
PLAN = 'c4598c5b64bfd2fe4934318a1037f9cbbb007879d9195031bc2430e4cea3dd4d'


def split_labs(receiver, labs):
    train = sorted(k for k,lab in labs.items() if lab != receiver)
    held = sorted(k for k,lab in labs.items() if lab == receiver)
    if not held or not train or {labs[k] for k in train}&{labs[k] for k in held}:
        raise ValueError('Require disjoint laboratories')
    return train,held


def aligned(genes, times, observed, target):
    index = {name:i for i,name in enumerate(genes)}
    if (len(index)!=len(genes) or not set(target)<=index.keys()
            or observed.shape!=(len(genes),len(times)) or len(set(target))!=len(target)):
        raise ValueError('Misaligned targets')
    return np.asarray(target), np.asarray(times), observed[[index[g] for g in target]]


def reference(training, genes, minutes):
    linear, center = [], []
    for labels,times,y in training:
        np.testing.assert_array_equal(labels,genes)
        trajectories = []
        for values in y:
            mask = np.isfinite(values)
            trajectories.append(np.interp(minutes,np.r_[0,times[mask]],np.r_[0,values[mask]]))
        linear.append(trajectories)
        center.append(np.interp(minutes,np.r_[0,times],np.r_[0,np.nanmedian(y,axis=0)]))
    pooled = np.mean(linear,axis=0)
    return dict(zero=np.zeros_like(pooled),linear=pooled,linear_25=.25*pooled,linear_50=.5*pooled,
                linear_75=.75*pooled,median=np.tile(np.mean(center,axis=0),(len(genes),1)))


def variants(values):
    pieces = {'inverse':'uncoupled','forest':'plain_forest','mixture':'common_half'}
    total = sum(values[name] for name in pieces)
    output = {}
    for name,control in pieces.items():
        others = total-values[name]
        output['omit_'+name] = others/2
        output['replace_'+name] = (others+values[control])/3
    output['joint'] = total/3
    return output


def load_design(folder,pin):
    if digest(folder/'SHA256SUMS') != pin:
        raise ValueError('Wrong assay source')
    hashes = {k:v for v,k in (r.split('  ',1) for r in (folder/'SHA256SUMS').read_text().splitlines())}
    if digest(folder/'design.json') != hashes['design.json']:
        raise ValueError('Design changed')
    return json.loads((folder/'design.json').read_bytes()), hashes


def assay(folder, series, design, hashes):
    name = 'score_only/'+series+'.npz'
    if digest(folder/name) != hashes[name]:
        raise ValueError('Incorrect assay hash')
    with np.load(folder/name) as f:
        np.testing.assert_array_equal(f['genes'], design['genes'])
        np.testing.assert_array_equal(f['minutes'], design['minutes'])
        observed = f['log2fc']
        if 'valid' in f:
            np.testing.assert_array_equal(f['valid'],np.isfinite(observed))
        return f['genes'],f['minutes'],observed


def issue(folder, prior, sources, receiver):
    design, hashes = load_design(sources,RNA)
    train,held = split_labs(receiver, {s:r['lab'] for s,r in design.items()})
    files = ['docs/repeat_systems_transfer_plan.md','docs/systems_inverse_plan.md','docs/systems_forest_plan.md',
             'scripts/systems_cell_issue.py','scripts/systems_cell_bridge.py','scripts/systems_transfer_issue.py',
             *['src/vhcell/systems_'+k+'.py' for k in ('regulation','inverse','forest','mixture')]]
    versions = {k:digest(REPO/k) for k in files}
    if versions[files[0]] != PLAN or digest(prior/'issued/issued.json') != ISSUE:
        raise ValueError('Wrong protocol or upstream simulation')
    inventory = json.loads((prior/'issued/issued.json').read_bytes())
    if digest(prior/'issued/full.npz') != inventory['files']['full.npz']:
        raise ValueError('Wrong native prediction')
    with np.load(prior/'issued/full.npz') as f:
        native = {k:f[k] for k in ('genes','minutes','rna','protein','precursor')}
    genes = sorted(set(native['genes']).intersection(*(r['genes'] for r in design.values())))
    if len(genes) != 5618:
        raise ValueError('Changed gene roster')
    idx = {name:i for i,name in enumerate(native['genes'])}
    clocks = {t:i for i,t in enumerate(native['minutes'])}
    read_native(prior/'sources', REPO/'results')
    evidence = load_evidence(prior/'sources', REPO/'results/human_mature_rna_chase_fit.json.gz')
    # No held assay is opened in this process. All receiving query times are public.
    training = [aligned(*assay(sources,k,design[k],hashes),genes) for k in train]
    minutes = np.unique(np.concatenate([design[k]['minutes'] for k in held]))
    values = reference(training,genes,minutes)
    values['native'] = native['rna'][np.ix_([clocks[t] for t in minutes],[idx[g] for g in genes])].T
    numerical = {}
    for label,kwargs in [('inverse',{}),('uncoupled',{'coupled':False}),('shuffled',{'shuffled':True})]:
        fitted = systems_inverse.fit(evidence, training, genes, **kwargs)
        numerical[label] = dict(iterations=int(fitted.iterations),residual=float(fitted.relative_residual))
        values[label] = fitted.predict(minutes)
    for label,biological in [('forest',True), ('plain_forest',False)]:
        values[label] = systems_forest.predict(evidence, training, genes, minutes, native,biological=biological)
    for label,half,null in [('mixture',evidence.rna_minutes,True),('common_half',{},True),
                            ('without_null',evidence.rna_minutes,False)]:
        values[label] = systems_mixture.predict(half,training,genes,minutes,use_null=null)
    values.update(variants(values))
    if not all(v.shape==(len(genes),len(minutes)) and np.isfinite(v).all() for v in values.values()):
        raise ArithmeticError('Incomplete training predictions')
    if not all(digest(REPO/k)==v for k,v in versions.items()):
        raise ValueError('Changed program during training')
    out = folder/receiver
    out.mkdir()
    outputs = {}
    for k in held:
        columns = np.searchsorted(minutes,design[k]['minutes'])
        path = out/(k+'.npz')
        with path.open('xb') as f:
            np.savez(f, genes=genes,minutes=minutes[columns],names=list(values),
                     predictions=np.stack([v[:,columns] for v in values.values()]))
        with np.load(path) as f:
            np.testing.assert_array_equal(f['predictions'],np.stack([v[:,columns] for v in values.values()]))
        outputs[k] = digest(path)
    with (out/'issued.json').open('x') as f:
        json.dump(dict(receiver=receiver,sources=train,design=hashes['design.json'],input=RNA,
                       code=versions,held=held,upstream=ISSUE,models=list(values),numerical=numerical,
                       outputs=outputs),f,indent=2,allow_nan=False)
    print(receiver,len(values),len(genes),numerical,digest(out/'issued.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','prior','sources'):
        parser.add_argument(key,type=Path)
    parser.add_argument('receiver',choices=('Kiselev','Weizmann'))
    issue(**vars(parser.parse_args()))
