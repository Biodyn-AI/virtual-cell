"""Paired early MCF10A assessments for the pre-issued MCF7 transfer."""
import json
from pathlib import Path
import sys

import numpy as np

from scripts.systems_promoters_score import (
    ATLAS, HISTORICAL, LEGACY, PIN, REPO, RNA, assay, bank, benchmarks, chromosome,
    coding_catalog, digest, duplicates, inventory, load_design, metrics, normal_pressure,
    panels, read_new, read_promoters, summarize, write_report)
from vhcell.systems_conservation import OUT, SIGNALS
from vhcell.systems_field import build_field, losses

PLAN = '092f7abc03533c4aa1c281300d8115d8e6491770af7e873107d63c41f7a8cc95'
ISSUE = '49d1491146058e60c4e64b0b88b941d0eb022d3b3c31e5bb0352085bcad1b0ac'
MANCHESTER = 'ba3f5b95410007dbb175b430dfc5f550a739b457026cd2ce58946fed201cb247'
CLOCKS = {'GSE69822':[15,40,90],'GSE33538':[30,60],'GSE53405':[20,40,60],
          'Manchester':[30,90]}
ROLES = (*HISTORICAL,'622','625','637','650','596','620')


def acute(name,measurement):
    genes,times,y = measurement
    keep = (times>0)&(times<=90)
    if times[keep].tolist()!=CLOCKS[name]:
        raise ValueError('Mismatch in acute times')
    return genes,times[keep],y[:,keep]


def direction(y,p,cutoff):
    use = np.isfinite(y)&(y!=0)&(abs(y)>=cutoff)
    n = int(use.sum())
    right = int((np.sign(y[use])==np.sign(p[use])).sum())
    flat = int((p[use]==0).sum())
    return dict(n=n,right=right,flat=flat,score=(right+.5*flat)/n if n else None)


def design(names,labels):
    return (*build_field(labels),[names.index(key) for key in labels])


def inputs(trial,selected):
    y,p,c = trial
    return y,p[selected],c


def read_predictions(roots):
    path = inventory(roots['650']/'issued',ISSUE,['curves.npz'])['curves.npz']
    meta = inventory(roots['622']/'issued',ATLAS,['metadata.npz'])['metadata.npz']
    with np.load(meta) as f:
        genes,chrom = f['genes'],f['chromosome']
    with np.load(path) as f:
        np.testing.assert_array_equal(f['genes'],genes)
        np.testing.assert_array_equal(f['minutes'],OUT)
        masks = {'all':np.ones(len(genes),bool),'mapped':f['support'],'strict':f['stringent']}
        if (set(f.files)!={'genes','minutes','support','stringent',*SIGNALS}
                or np.any(f['zero']) or np.any(masks['strict']&~masks['mapped'])):
            raise ValueError('Invalid cross-cell forecast')
        new = {name:{'rna':f[name].T} for name in SIGNALS if name!='zero'}
    original,clock,store = bank(roots,HISTORICAL)
    if not np.array_equal([clock[t] for t in OUT],np.arange(len(OUT))):
        raise ValueError('Cannot align forecast clocks')
    old = {k:store[k] for k in benchmarks(store)}
    if 'zero' not in old or len(old)!=43:
        raise ValueError('Missing prior direct models')
    del store
    legacy = read_new(roots['625'],LEGACY,clock,genes)
    promoters = read_promoters(roots['637'],clock,genes)
    catalog = coding_catalog(roots['594'])
    np.testing.assert_array_equal(chrom,[chromosome(catalog[g]) for g in genes])
    if len(legacy)!=14 or len(promoters)!=15:
        raise ValueError('Incomplete direct comparison')
    return genes,original,clock,chrom,old,{**legacy,**promoters,**new},masks


def observed(roots,scope):
    if scope=='original':
        info,hashes = load_design(roots['596'],RNA)
        if set(info)!=set(CLOCKS)-{'Manchester'}:
            raise ValueError('Missing series')
        return {s:acute(s,assay(roots['596'],s,entry,hashes)) for s,entry in info.items()}
    if scope!='external':
        raise ValueError('Unexpected assessment')
    source = roots['620']/'score_only/E-MTAB-9881.npz'
    if digest(source)!=MANCHESTER:
        raise ValueError('Manchester panel changed')
    with np.load(source) as f:
        return {'Manchester':acute('Manchester',(f['genes'],f['minutes'],f['y']))}


def study(out,scope,*paths):
    roots = dict(zip(ROLES,paths,strict=True))
    if digest(REPO/'docs/repeat_systems_conservation_test_plan.md')!=PLAN:
        raise ValueError('Unregistered assessment')
    normal_pressure()
    genes,original,clock,chrom,old,new,masks = read_predictions(roots)
    names = [*old,*new]
    if len(set(names))!=104:
        raise ValueError('Label collision')
    field = {'family':list(SIGNALS),'expanded':names}
    overview = dict(scope=scope,plan=PLAN,issue=ISSUE,
                    direct={**HISTORICAL,'622':ATLAS,'625':LEGACY,'637':PIN},
                    assay=RNA if scope=='original' else MANCHESTER,models=names,
                    metrics={},direction={},duplicates={},files={},summary={})
    out.mkdir()
    def compare(key,panel,kind,labels,titles,spec,roster,components):
        normal_pressure()
        tag = '_'.join([key,panel,kind])
        print(tag,len(titles),flush=True)
        rows = summarize(components,titles,spec,['conserved'],650)
        report = dict(chromosomes=roster,models=labels,seed=650,comparisons=rows,
                      losses=[dict(counts=n.tolist(),sums=v.tolist()) for v,n in components])
        sub = out/tag
        sub.mkdir()
        write_report(sub,report)
        overview['files'][tag] = digest(sub/'comparisons.json.gz')
        overview['summary'][tag] = [r for r in rows if r['comparison'] in
                                   {*labels,'field','own_pairs'}]
    groups = {}
    for key,obs in observed(roots,scope).items():
        normal_pressure()
        groups[key] = panels(obs,genes,original,clock,chrom,old,new,'rna',masks)
        for panel,trial in groups[key].items():
            tag = key+'_'+panel
            overview['metrics'][tag] = metrics(trial,names,obs[1])
            y,p,c = trial
            overview['duplicates'][tag] = duplicates(names,p)
            overview['direction'][tag] = {label:{str(t):direction(y,v,t) for t in (0,.1)}
                                          for label,v in zip(names,p,strict=True)}
    for panel in masks:
        for kind,labels in field.items():
            titles,spec,selected = design(names,labels)
            constituents = {}
            for key,group in groups.items():
                normal_pressure()
                y,p,c = inputs(group[panel],selected)
                roster = sorted(set(c[np.isfinite(y).any(1)]))
                part = losses(y,p,c,roster,spec)
                compare(key,panel,kind,labels,titles,spec,roster,[part])
                if key in ('GSE33538','GSE53405'):
                    constituents[key] = roster,part
            if constituents:
                common = sorted(set.union(*(set(r) for r,_ in constituents.values())))
                pieces = []
                for r,(v,n) in constituents.values():
                    idx = [common.index(c) for c in r]
                    padded = np.zeros((len(common),len(titles)))
                    counts = np.zeros(len(common),dtype=int)
                    padded[idx],counts[idx] = v,n
                    pieces.append((padded,counts))
                compare('Weizmann',panel,kind,labels,titles,spec,common,pieces)
    write_report(out,overview)


if __name__=='__main__':
    study(Path(sys.argv[1]),sys.argv[2],*map(Path,sys.argv[3:]))
