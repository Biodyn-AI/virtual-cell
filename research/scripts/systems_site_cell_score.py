"""Study 662. Compare the coupled simulation and all direct RNA and protein alternatives."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import systems_site_cell_issue as issue
from scripts.systems_feedback_score import (
    LATE, RNA, PROTEIN, REPO, assay, bank, benchmarks, chromosome, coding_catalog,
    digest, load_design, match_at_day, metrics, write_report,
)
from scripts.systems_proteostasis_issue import ATLAS, inventory
from scripts.systems_proteostasis_score import HISTORICAL, panels, partition, read_new
from scripts.systems_promoters_score import (
    LEGACY, PIN as PROMOTERS, SEED, read_promoters, normal_pressure,
)
from scripts.systems_transfer_field import duplicates
from vhcell.systems_site_cell import MODES
from vhcell.systems_comparison import averages
from vhcell.systems_field import build_field, losses, _summaries

PLAN = '1166f4cab03869b3ce8176aeea51e59d67bac40c16c67ab1339656de6eec9627'
ADDENDUM = 'b747d2c4d274956387cdead592bb88713562ff5b52e8ec787589fa4244d3fada'
PIN = '593bd070a44a0cc7573cb3906ce7d70ed7fe667ac09e980b76a15e966f46aa38'
REQUIRED = dict(study=661,plan=issue.PLAN,nominee='coupled',native=issue.GROSS,
                inputs={k:v[0] for k,v in issue.BANK.items()},complexes=issue.rates.INPUTS['complexes.json'])
NOMINEE = '661.coupled'
SCALES = dict(tenth=.1,double=2.,quadruple=4.)


def cell(folder,clock,genes):
    dest = folder/'issued'
    files = inventory(dest,PIN,[name+'.npz' for name in MODES])
    receipt = json.loads((dest/'issued.json').read_bytes())
    times = sorted(clock,key=clock.get)
    if (any(receipt[k]!=v for k,v in REQUIRED.items()) or list(receipt['modes'])!=list(MODES)
            or set(receipt['files'])!=set(files) or receipt['minutes']!=times):
        raise ValueError('Different cell study')
    predictions = {}
    for mode in MODES:
        with np.load(files[mode+'.npz']) as f:
            if not np.array_equal(f['genes'],genes) or not np.array_equal(f['minutes'],times):
                raise ValueError('Invalid gene or minute axis')
            pair = {k:f[k] for k in ('rna','protein')}
        if any(v.shape!=(len(times),len(genes)) or not np.isfinite(v).all() for v in pair.values()):
            raise ValueError('Invalid estimate')
        if mode=='zero':
            if max(np.max(abs(v)) for v in pair.values())>1e-11:
                raise ValueError('Perturbed rest')
        elif mode=='half_step':
            if max(abs(v-predictions[NOMINEE][k]).max() for k,v in pair.items())>.002:
                raise ValueError('Unstable integration')
        else:
            predictions['661.'+mode] = pair
    for name,value in SCALES.items():
        predictions['661.'+name] = {k:v*value for k,v in predictions[NOMINEE].items()}
    return predictions


def contests(names,spec,existing):
    before = set(existing)
    if NOMINEE in before or not before<set(names):
        raise ValueError('Invalid prior roster')
    scale = {'zero':0.,**{'661.'+k:v for k,v in SCALES.items()}}
    groups = dict(field=set(),own_pairs=set(),distinct=set(),historical=set())
    for i,(l,r,w) in enumerate(spec):
        a,b = names[l],names[r]
        if NOMINEE in (a,b):
            if l!=r:
                groups['own_pairs'].add(i)
            continue
        groups['field'].add(i)
        if a in before and b in before:
            groups['historical'].add(i)
        # Exclude symbolic identities only. Coincidences on a panel must remain.
        if a in scale and b in scale and w*scale[a]+(1-w)*scale[b]==1.:
            continue
        groups['distinct'].add(i)
    return groups


def assess(entries,titles,groups,draws):
    values,counts = (np.stack(group) for group in zip(*entries,strict=True))
    width = counts.shape[1]
    choice = np.random.default_rng(SEED).integers(width,size=(draws,width))
    weights = np.zeros((1+width+draws,width))
    weights[0] = 1.
    weights[1:1+width] = 1.-np.eye(width)
    np.add.at(weights[-draws:],(np.arange(draws)[:,None],choice),1.)
    idx = titles.index(NOMINEE)
    candidate = averages(values[:,:,[idx]],counts,weights)[:,0]
    best = np.full((len(weights),len(groups)),np.inf)
    winners = [None]*len(groups)
    ids = [i for i in range(len(titles)) if i!=idx]
    for start in range(0,len(ids),96):
        block = ids[start:start+96]
        table = averages(values[:,:,block],counts,weights)
        labels = [titles[i] for i in block]
        yield from _summaries(labels,candidate,table,labels,[1]*len(labels),width,draws,NOMINEE)
        for j,allowed in enumerate(groups.values()):
            selected = [k for k,i in enumerate(block) if i in allowed]
            if not selected:
                continue
            first = selected[int(table[0,selected].argmin())]
            if table[0,first]<best[0,j]:
                winners[j] = labels[first]
            np.minimum(best[:,j],table[:,selected].min(1),out=best[:,j])
    yield from _summaries(list(groups),candidate,best,winners,[len(v) for v in groups.values()],
                          width,draws,NOMINEE)


def summarize_panel(trials,labels,existing,field):
    titles,spec = field
    if titles[:len(labels)]!=labels:
        raise ValueError('Mismatched field')
    groups = contests(titles,spec,existing)
    roster = sorted(set.union(*(set(c[np.isfinite(y).any(1)]) for y,p,c in trials)))
    entries = [losses(*trial,roster,spec) for trial in trials]
    rows = list(assess(entries,titles,groups,16384))
    if any(r['gain']>0 and r['comparison'] in ('distinct','field') for r in rows):
        rows.extend(assess(entries,titles,groups,65536))
    for row in rows:
        if row['comparison'] in ('distinct','zero','637.full'):
            print(row['comparison'],row['winner'],round(row['gain_pct'],6),flush=True)
    return dict(chromosomes=roster,models=labels,seed=SEED,comparisons=rows,
                losses=[dict(counts=n.tolist(),sums=v.tolist()) for v,n in entries])


def score(out,folders,pin):
    if digest(REPO/'docs/repeat_systems_site_cell_test_plan.md')!=PLAN or pin!=PIN:
        raise ValueError('Assessment protocol or issue changed')
    if digest(REPO/'docs/repeat_systems_site_cell_test_addendum.md')!=ADDENDUM:
        raise ValueError('Assessment protocol or issue changed')
    normal_pressure()
    aux = inventory(folders['622']/'issued',ATLAS,['metadata.npz'])
    with np.load(aux['metadata.npz']) as f:
        genes = f['genes']
        chrom = f['chromosome']
        original,clock,store = bank(folders,HISTORICAL)
        masks = partition(genes,original,f)
    catalog = coding_catalog(folders['594'])
    np.testing.assert_array_equal(chrom,[chromosome(catalog[g]) for g in genes])
    old = {k:store[k] for k in benchmarks(store)}
    del store
    legacy = read_new(folders['625'],LEGACY,clock,genes)
    promoters = read_promoters(folders['637'],clock,genes)
    if (len(old),len(legacy),len(promoters))!=(43,14,15):
        raise ValueError('Incomplete direct field')
    coupled = cell(folders['661'],clock,genes)
    new = {**legacy,**promoters,**coupled}
    existing = [*old,*legacy,*promoters]
    labels = [*existing,*coupled]
    if len(labels)!=87:
        raise ValueError('Unexpected cell roster')
    field = build_field(labels)
    observed = {}
    assays = {'596':RNA,'597':PROTEIN,'602':LATE}
    for n,key in assays.items():
        design,hashes = load_design(folders[n],key)
        if n=='597':
            design = {'protein':design}
        for series,entry in design.items():
            observed[series] = assay(folders[n],series,entry,hashes)
    observed['matched_rna'],observed['matched_protein'] = match_at_day(
        observed['GSE282654'],observed['protein'])
    groups = {'Weizmann':['GSE33538','GSE53405'],'OHSU':['GSE152409','GSE282654']}
    seen = set.union(*(set(keys) for keys in groups.values()))
    groups.update({key:[key] for key in observed if key not in seen})
    overview = dict(issued={**HISTORICAL,'622':ATLAS,'625':LEGACY,'637':PROMOTERS,'661':PIN},assays=assays,models=labels,
                    metrics={},duplicates={},files={},summary={},coverage={})
    out.mkdir()
    def save(name,keys,trials):
        normal_pressure()
        print(name,flush=True)
        report = summarize_panel(trials,labels,existing,field)
        report['series'] = keys
        folder = out/name
        folder.mkdir()
        write_report(folder,report)
        overview['files'][name] = digest(folder/'comparisons.json.gz')
        overview['summary'][name] = [r for r in report['comparisons']
            if r['comparison'] in labels or r['comparison'] in ('field','own_pairs','historical','distinct')]

    for group,keys in groups.items():
        blocks = {}
        for k in keys:
            kind = 'protein' if k.endswith('protein') else 'rna'
            blocks[k] = panels(observed[k],genes,original,clock,chrom,old,new,kind,masks)
            for panel,trial in blocks[k].items():
                name = k+'_'+panel
                mask = np.isfinite(trial[0])
                overview['metrics'][name] = metrics(trial,labels,observed[k][1])
                overview['duplicates'][name] = duplicates(labels,trial[1])
                overview['coverage'][name] = dict(assigned=len(mask),measured=int(mask.any(1).sum()),
                    observations=int(mask.sum()),minutes=observed[k][1].tolist())
                save(name,[k],[trial])
        if len(keys)>1:
            for panel in masks:
                save(group+'_'+panel,keys,[blocks[k][panel] for k in keys])
    write_report(out,overview)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    run = json.loads(args.spec.read_bytes())
    score(args.output,{k:Path(v) for k,v in run['folders'].items()},run['pin'])
