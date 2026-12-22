"""Study 640. Evaluate the predeclared study 637 forward model with the study 628 protocol."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from scripts.systems_feedback_score import (
    LATE, RNA, PROTEIN, REPO, assay, bank, benchmarks, chromosome, coding_catalog,
    digest, load_design, match_at_day, metrics, summarize, write_report,
)
from scripts.systems_proteostasis_issue import ATLAS, inventory
from scripts.systems_proteostasis_score import HISTORICAL, panels, partition, read_new
from scripts.systems_transfer_field import duplicates
from vhcell.systems_promoters import MODES
from vhcell.systems_comparison import averages
from vhcell.systems_field import build_field, losses, _summaries

PLAN = 'b91fd526dd5839b8839906fe3cd9aa7f0e218b478dadb56aa4fbfc1a50ea88b3'
LEGACY = 'bf0d68f9a8dfba3aa2e05078a50775330265b36947b445f0e1474b0e999667f3'
PIN = '331fbe8153347cad42451f757f3c8366e65e935d5d5405d5dfd605749637b37a'
DIAGNOSTICS = ('zero','tiny','half_step')
REQUIRED = dict(study=637, cell=HISTORICAL['594'], atlas=ATLAS, legacy=LEGACY,
    chromatin='77d53287034e18c69fcf8d0b0659283f0d71cc6e9d72c0634ecf5ac85878fc97',
    stability='6697dfcbed94151f7d601daaebbb566129aabdbda92ab8c16393999033c42574',
    exact_replay='1533ef1f68b9ffefc58160af0eca28b7d4651253712b025f7a2865ac29131103',
    nominee='full',forecasts=list(MODES),diagnostics=list(DIAGNOSTICS))
NOMINEE = '637.full'
SEED = 637


def normal_pressure():
    if sys.platform=='darwin':
        while subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']).strip()!=b'1':
            time.sleep(10)


def read_promoters(folder,clock,genes):
    dest = folder/'issued'
    modes = (*MODES,*DIAGNOSTICS)
    files = inventory(dest,PIN,[name+'.npz' for name in modes])
    receipt = json.loads((dest/'issued.json').read_bytes())
    times = sorted(clock,key=clock.get)
    if (any(receipt[k]!=v for k,v in REQUIRED.items()) or set(receipt['modes'])!=set(modes)
            or set(receipt['files'])!=set(files) or receipt['minutes']!=times):
        raise ValueError('Different promoter study')
    predictions = {}
    for mode in modes:
        with np.load(files[mode+'.npz']) as f:
            if not np.array_equal(f['genes'],genes) or not np.array_equal(f['minutes'],times):
                raise ValueError('Invalid gene or minute axis')
            pair = {k:f[k] for k in ('rna','protein')}
        if any(v.shape!=(len(times),len(genes)) or not np.isfinite(v).all() for v in pair.values()):
            raise ValueError('Invalid estimate')
        if mode=='zero' and max(np.max(abs(v)) for v in pair.values())>1e-11:
            raise ValueError('Perturbed rest')
        if mode in MODES:
            predictions['637.'+mode] = pair
    return predictions


def subsets(names,spec,former,existing):
    before, through = set(former), set(existing)
    if not before < through or '625.full' not in through-before or NOMINEE in through:
        raise ValueError('Invalid historical scope')
    members = dict(historical=through,prior_field=through-{'625.full'},pre625=before)
    return {key:[i for i,(l,r,_) in enumerate(spec) if names[l] in labels and names[r] in labels]
            for key,labels in members.items()}


def historical_only(entries,titles,groups,draws):
    """Update all three historical subsets together in bounded chunks."""
    values,counts = (np.stack(group) for group in zip(*entries,strict=True))
    width = counts.shape[1]
    choice = np.random.default_rng(SEED).integers(width,size=(draws,width))
    weights = np.zeros((1+width+draws,width))
    weights[0] = 1.
    weights[1:1+width] = 1.-np.eye(width)
    np.add.at(weights[-draws:],(np.arange(draws)[:,None],choice),1.)
    candidate = averages(values[:,:,[titles.index(NOMINEE)]],counts,weights)[:,0]
    best = np.full((len(weights),len(groups)),np.inf)
    winners = [None]*len(groups)
    existing = groups['historical']
    sets = [set(ids) for ids in groups.values()]
    for start in range(0,len(existing),96):
        ids = existing[start:start+96]
        table = averages(values[:,:,ids],counts,weights)
        for j,allowed in enumerate(sets):
            included = [i for i,k in enumerate(ids) if k in allowed]
            if not included:
                continue
            first = included[int(table[0,included].argmin())]
            if table[0,first]<best[0,j]:
                winners[j] = titles[ids[first]]
            np.minimum(best[:,j],table[:,included].min(1),out=best[:,j])
    return list(_summaries(list(groups),candidate,best,winners,[len(s) for s in sets],
                           width,draws,NOMINEE))


def summarize_panel(trials,labels,former,existing,field):
    titles,spec = field
    if titles[:len(labels)]!=labels:
        raise ValueError('Mismatched field')
    groups = subsets(titles,spec,former,existing)
    roster = sorted(set.union(*(set(c[np.isfinite(y).any(1)]) for y,p,c in trials)))
    entries = [losses(*trial,roster,spec) for trial in trials]
    rows = summarize(entries,titles,spec,[NOMINEE],SEED)
    for count in sorted({r['draws'] for r in rows}):
        rows.extend(historical_only(entries,titles,groups,count))
    return dict(chromosomes=roster,models=labels,seed=SEED,comparisons=rows,
                losses=[dict(counts=n.tolist(),sums=v.tolist()) for v,n in entries])


def score(out,folders,pin):
    if digest(REPO/'docs/repeat_systems_promoters_test_plan.md')!=PLAN or pin!=PIN:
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
    new = {**legacy,**promoters}
    existing = [*old,*legacy]
    labels = [*existing,*promoters]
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
    overview = dict(issued={**HISTORICAL,'622':ATLAS,'625':LEGACY,'637':PIN},assays=assays,models=labels,
                    metrics={},duplicates={},files={},summary={},coverage={})
    out.mkdir()
    def save(name,keys,trials):
        normal_pressure()
        print(name,flush=True)
        report = summarize_panel(trials,labels,list(old),existing,field)
        report['series'] = keys
        folder = out/name
        folder.mkdir()
        write_report(folder,report)
        overview['files'][name] = digest(folder/'comparisons.json.gz')
        overview['summary'][name] = [r for r in report['comparisons']
            if r['comparison'] in labels or r['comparison'] in ('field','own_pairs','historical','pre625','prior_field')]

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
