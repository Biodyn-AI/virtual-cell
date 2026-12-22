"""Evaluate ribosome competition with unbiased coverage outside the earlier signed panel."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.systems_feedback_score import (PINS, LATE, RNA, PROTEIN, REPO, assay, bank,
    benchmarks, chromosome, coding_catalog, digest, load_design, match_at_day, metrics,
    summarize, write_report)
from scripts.systems_proteostasis_issue import ATLAS, inventory
from scripts.systems_transfer_field import duplicates
from vhcell.systems_proteostasis import MODES
from vhcell.systems_comparison import averages
from vhcell.systems_field import build_field, losses, _summaries

HISTORICAL = {**PINS,'606':'378edda7a8448453a25f2b3eafc554772ce2015a674b97934b5f3fc44fd9a362'}
PLAN = 'af1698c3227285d06e0777e0a4900a279230aad71b04330945e8d8d1ea1a272c'


def partition(genes,original,meta):
    direct = meta['modeled']
    if (not np.array_equal(genes,meta['genes']) or not np.array_equal(genes[direct],original)
            or len(set(genes))!=len(genes)):
        raise ValueError('Mismatched kinetic or calibration axis')
    peers = ~direct&(meta['pathway_reachable']|meta['gpr_reachable'])
    return dict(modeled=direct,coding=np.ones(len(genes),bool),peers=peers,other=~(direct|peers))


def read_new(folder,pin,clock,genes):
    dest = folder/'issued'
    files = inventory(dest,pin,[mode+'.npz' for mode in MODES])
    receipt = json.loads((dest/'issued.json').read_bytes())
    if receipt['atlas']!=ATLAS or receipt['nominee']!='full':
        raise ValueError('Unrecognized candidate')
    new = {}
    for mode in MODES:
        with np.load(files[mode+'.npz']) as f:
            np.testing.assert_array_equal(f['genes'],genes)
            np.testing.assert_array_equal(f['minutes'],[k for k in sorted(clock,key=clock.get)])
            pair = {k:f[k] for k in ('rna','protein')}
        if mode=='zero':
            if max(np.max(abs(v)) for v in pair.values())>1e-11:
                raise ValueError('Perturbed rest')
        else:
            new['625.'+mode] = pair
    return new


def panels(observation,genes,original,clock,chrom,old,new,kind,masks):
    symbols,times,y = observation
    if len(set(symbols))!=len(symbols):
        raise ValueError('Duplicated measurements')
    index = {name:i for i,name in enumerate(genes)}
    ids = np.array([i for i,name in enumerate(symbols) if name in index])
    positions = np.array([index[symbols[i]] for i in ids])
    slots = [clock[t] for t in times]
    direct = {name:i for i,name in enumerate(original)}
    old_ids = np.array([direct.get(symbols[i],-1) for i in ids])
    available = old_ids>=0
    forecasts = np.zeros((len(old)+len(new),len(ids),len(slots)))
    for i,curves in enumerate(old.values()):
        forecasts[i,available] = curves[kind][np.ix_(slots,old_ids[available])].T
    for i,curves in enumerate(new.values(),len(old)):
        forecasts[i] = curves[kind][np.ix_(slots,positions)].T
    out = {}
    for key,mask in masks.items():
        subset = mask[positions]
        out[key] = y[ids[subset]],forecasts[:,subset],chrom[positions[subset]]
    return out


def historical_only(entries,titles,spec,old,draws):
    """Reselect the earlier rival without materializing a draws-by-pairs matrix."""
    values,counts = (np.stack(group) for group in zip(*entries,strict=True))
    width = counts.shape[1]
    choice = np.random.default_rng(625).integers(width,size=(draws,width))
    weights = np.zeros((1+width+draws,width))
    weights[0] = 1.
    weights[1:1+width] = 1.-np.eye(width)
    np.add.at(weights[-draws:],(np.arange(draws)[:,None],choice),1.)
    keep = [i for i,(l,r,_) in enumerate(spec) if titles[l] in old and titles[r] in old]
    candidate = averages(values[:,:,[titles.index('625.full')]],counts,weights)[:,0]
    best = np.full(len(weights),np.inf)
    winner = None
    for start in range(0,len(keep),96):
        ids = keep[start:start+96]
        table = averages(values[:,:,ids],counts,weights)
        if table[0].min()<best[0]:
            winner = titles[ids[int(table[0].argmin())]]
        np.minimum(best,table.min(1),out=best)
    return next(_summaries(['historical'],candidate,best[:,None],[winner],[len(keep)],
                           width,draws,'625.full'))


def summarize_panel(trials,labels,old,field):
    titles,spec = field
    if titles[:len(labels)]!=labels:
        raise ValueError('Mismatched field')
    roster = sorted(set.union(*(set(c[np.isfinite(y).any(1)]) for y,p,c in trials)))
    entries = [losses(*trial,roster,spec) for trial in trials]
    rows = summarize(entries,titles,spec,['625.full'],625)
    for count in sorted({r['draws'] for r in rows}):
        rows.append(historical_only(entries,titles,spec,set(old),count))
    return dict(chromosomes=roster,models=labels,seed=625,comparisons=rows,
                losses=[dict(counts=n.tolist(),sums=v.tolist()) for v,n in entries])


def score(out,folders,pin):
    if digest(REPO/'docs/repeat_systems_proteostasis_test_plan.md')!=PLAN:
        raise ValueError('Assessment protocol changed')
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
    new = read_new(folders['625'],pin,clock,genes)
    labels = [*old,*new]
    assert len(old)==43 and len(new)==14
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
    overview = dict(issued={**HISTORICAL,'625':pin},assays=assays,models=labels,
                    metrics={},duplicates={},files={},summary={},coverage={})
    out.mkdir()
    def save(name,keys,trials):
        print(name,flush=True)
        report = summarize_panel(trials,labels,list(old),field)
        report['series'] = keys
        folder = out/name
        folder.mkdir()
        write_report(folder,report)
        overview['files'][name] = digest(folder/'comparisons.json.gz')
        overview['summary'][name] = [r for r in report['comparisons']
            if r['comparison'] in labels or r['comparison'] in ('field','own_pairs','historical')]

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
