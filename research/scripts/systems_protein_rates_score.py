"""Study 644. Score frozen endpoint protein forecasts, without recalibration."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from scripts.systems_feedback_score import (PINS, PROTEIN, REPO, assay, bank, benchmarks,
    chromosome, coding_catalog, digest, load_design)
from scripts.systems_translation_score import CONTEXT, collapse, extend
from scripts.systems_proteostasis_score import ATLAS, inventory, read_new
from vhcell.systems_comparison import diagnostics
from vhcell.systems_field import build_field, losses, _summaries

PLAN='035ca36de3765f762aa63357698399dacc9903e7b25b1d545f98f3797d2dd3ce'
PREDICTIONS={**PINS,'606':CONTEXT,'622':ATLAS,
    '614':'f2f9b1b073b2f68faa7499acd39ba96558d810a41f20e4c63bf4ebd1a1d85faf',
    '625':'bf0d68f9a8dfba3aa2e05078a50775330265b36947b445f0e1474b0e999667f3',
    '639':'5f69c6d976e20e6c1a46762d6871697e093595bf3289e12da5cfce6baba2462e'}
FOLDERS={'594':'cell','597':'protein-reference','601':'adaptation','603':'feedback',
         '606':'context','614':'translation','622':'atlas','625':'proteostasis','639':'protein-rates'}
CODE=('docs/repeat_systems_protein_rates_test_plan.md','scripts/systems_protein_rates_score.py',
      'tests/test_systems_protein_rates_score.py','scripts/systems_translation_score.py',
      'scripts/systems_proteostasis_score.py','scripts/systems_proteostasis_issue.py',
      'scripts/systems_feedback_score.py','scripts/systems_score.py','scripts/systems_transfer_issue.py',
      'src/vhcell/systems_comparison.py','src/vhcell/systems_field.py')


def guard(permitted):
    allowed=os.path.abspath(permitted)
    def audit(event,args):
        if event=='open' and isinstance(args[0],(bytes,str)):
            path=os.path.abspath(os.fsdecode(args[0]))
            if '/score_only/' in path and path!=allowed:
                raise PermissionError(path)
    return audit


def conditional(root,family,size):
    source=root/'issued'
    paths=inventory(source,PREDICTIONS[family],['protein.npz'])
    info=json.loads((source/'issued.json').read_bytes())
    with np.load(paths['protein.npz'],allow_pickle=False) as f:
        names=f['names'].tolist()
        curves=f['predictions']
        keys={'names','minutes','genes','predictions'}
        genes=f['genes']
        masks={k:f[k] for k in f.files if k not in keys}
        if (len(set(names))!=size or names!=info['methods'] or names[-1]!=info['nominee']
                or len(set(genes))!=7245 or len(genes)!=7245 or list(f['minutes'])!=[1440]
                or curves.shape!=(size,7245,1) or not np.isfinite(curves).all()
                or any(v.dtype!=bool or v.shape!=genes.shape for v in masks.values())):
            raise ValueError('Incorrect conditional design')
    return genes,dict(zip(names,curves[:,:,0],strict=True)),masks


def forecasts(folders):
    genes,old,masks=conditional(folders['614'],'614',53)
    target,new,annotations=conditional(folders['639'],'639',59)
    np.testing.assert_array_equal(genes,target)
    for k,v in masks.items():
        np.testing.assert_array_equal(v,annotations[k])
    original,clock,store=bank(folders,{**PINS,'606':CONTEXT})
    np.testing.assert_array_equal(masks['modeled'],np.isin(genes,original))
    np.testing.assert_array_equal(masks['matched'],masks['finite_rna'] & masks['modeled'])
    if masks['matched'].sum()!=2760 or masks['finite_rna'].sum()!=7172:
        raise ValueError('Unexpected original panel')
    names=benchmarks(store)
    earlier=np.stack([store[k]['protein'][clock[1440]] for k in names])
    direct=dict(zip(names,extend(genes,original,earlier),strict=True))
    historical=collapse(direct,old)
    atlas=inventory(folders['622']/'issued',ATLAS,['metadata.npz'])
    with np.load(atlas['metadata.npz']) as f:
        axis=f['genes']
        ids=np.searchsorted(axis,genes)
        np.testing.assert_array_equal(axis[ids],genes)
        chrom=f['chromosome'][ids]
    catalog=coding_catalog(folders['594'])
    np.testing.assert_array_equal(chrom,[chromosome(catalog[g]) for g in genes])
    updated={k:p['protein'][clock[1440],ids]
             for k,p in read_new(folders['625'],PREDICTIONS['625'],clock,axis).items()}
    combined={**historical,**updated,**new}
    if (len(direct),len(historical),len(updated),len(combined))!=(43,93,14,166):
        raise ValueError('Incorrect forecast roster')
    return genes,combined,annotations,chrom,set(historical),set(direct)|set(updated)


def tied(forecasts):
    aliases=[k for k,v in forecasts.items() if k!='rates' and np.array_equal(v,forecasts['rates'])]
    labels=[k for k in forecasts if k not in aliases]
    return labels,np.stack([forecasts[k] for k in labels]),aliases


def distinct(values,spec):
    unique=set()
    for i,j,w in spec:
        curve=w*values[i]+(1-w)*values[j]
        curve[curve==0.]=0.
        unique.add(sha256(curve.tobytes()).digest())
    return len(unique)


def groups(labels,spec,original,direct):
    """Return column indices in stable forecast order. Shares are applied before MAE."""
    linear={k for k in labels if k.startswith('rna_') and k[4:].isdigit()}
    centered={k for k in labels if k.startswith(('rates_rna_mass_','rates_mass_rna_'))}
    shifts={k for k in labels if k.startswith('rates_constant_')}
    offset=shifts|{'zero','rates_mean_only','rates_offset','rates_offset_raw'}
    offset.update(k for k in labels if k.startswith('rates_rna_offset_'))
    families=dict(direct=direct,conditional=(set(labels)-direct)|{'zero'},
                  original=original,historical=original-{'translation'},
                  new=set(labels)-original-direct,constants=shifts|{'zero'},
                  no_gene=offset,simple=offset|linear|centered)
    selected={k:[] for k in ('field','own_pairs','single','linear','centered',
                             'shift_linear','offset_linear',*families)}
    for index,(i,j,_) in enumerate(spec):
        pair={labels[i],labels[j]}
        if 'rates' in pair:
            if i!=j:
                selected['own_pairs'].append(index)
            continue
        selected['field'].append(index)
        for key,family in families.items():
            if pair<=family:
                selected[key].append(index)
        if i==j:
            selected['single'].append(index)
            if pair<=linear:
                selected['linear'].append(index)
            if pair<=centered:
                selected['centered'].append(index)
        if pair&linear and pair&offset:
            selected['offset_linear'].append(index)
            if pair&shifts:
                selected['shift_linear'].append(index)
    return selected


def assess(sums,counts,names,families,draws,chunk=96):
    """Yield per-label comparisons and simultaneously reselect every family by block."""
    width=len(counts)
    choice=np.random.default_rng(639).integers(width,size=(draws,width))
    weights=np.ones((1+width+draws,width))
    weights[1:1+width]-=np.eye(width)
    weights[-draws:]=0.
    np.add.at(weights[-draws:],(np.arange(draws)[:,None],choice),1.)
    denom=weights@counts
    if np.min(denom)<=0 or not np.isfinite(sums).all():
        raise ValueError('Missing chromosome coverage')
    nominee=names.index('rates')
    chosen=(weights@sums[:,nominee])/denom
    best=np.full((len(weights),len(families)),np.inf)
    winners=[None]*len(families)
    membership=np.zeros((len(names),len(families)),bool)
    for j,ids in enumerate(families.values()):
        if not ids or nominee in ids:
            raise ValueError('Invalid rival group')
        membership[ids,j]=True
    rivals=[i for i in range(len(names)) if i!=nominee]
    for start in range(0,len(rivals),chunk):
        ids=rivals[start:start+chunk]
        scores=(weights@sums[:,ids])/denom[:,None]
        # Keep the draw dimension contiguous for the individual percentiles.
        scores=np.asfortranarray(scores)
        current=[names[i] for i in ids]
        yield from _summaries(current,chosen,scores,current,[1]*len(ids),width,draws,'rates')
        for j,mask in enumerate(membership[ids].T):
            if not mask.any():
                continue
            eligible=np.flatnonzero(mask)
            winner=eligible[scores[0,mask].argmin()]
            if scores[0,winner]<best[0,j]:
                winners[j]=names[ids[winner]]
            candidate=scores if mask.all() else scores[:,mask]
            np.minimum(best[:,j],candidate.min(axis=1),out=best[:,j])
    yield from _summaries(list(families),chosen,best,winners,
                          [len(ids) for ids in families.values()],width,draws,'rates')


def score_panel(out,key,y,curves,chrom,original,direct):
    labels,p,aliases=tied(curves)
    names,spec=build_field(labels)
    families=groups(labels,spec,original,direct)
    roster=sorted(set(chrom))
    sums,counts=losses(y[:,None],p[:,:,None],chrom,roster,spec)
    with (out/(key+'_losses.npz')).open('xb') as f:
        np.savez_compressed(f,names=np.array(names),chromosomes=np.array(roster),counts=counts,sums=sums)
    summary=[]
    points=sums.sum(0)
    repeat=points[names.index('rates')]<points[families['field']].min()
    with (out/(key+'_comparisons.csv.gz')).open('xb') as f, gzip.GzipFile(
            fileobj=f,mode='wb',mtime=0,compresslevel=3) as compressed:
        import io
        with io.TextIOWrapper(compressed,encoding='utf-8',newline='') as stream:
            writer=None
            for draws in ([16384,65536] if repeat else [16384]):
                for row in assess(sums,counts,names,families,draws):
                    if writer is None:
                        writer=csv.DictWriter(stream,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    if row['comparison'] in families or row['comparison'] in labels:
                        summary.append(row)
                    if row['comparison']=='field':
                        print(key,draws,row['winner'],row['gain_pct'],flush=True)
    return dict(observed=len(y),models=labels,expanded=len(names),unique=distinct(p,spec),
                aliases=aliases,chromosomes=roster,counts=counts.tolist(),comparisons=summary)


def score(analyses,out):
    code={k:digest(REPO/k) for k in CODE}
    if code[CODE[0]]!=PLAN:
        raise ValueError('Altered plan')
    folders={k:analyses/('2026-12-18-systems-'+v) for k,v in FOLDERS.items()}
    sys.addaudithook(guard(folders['597']/'score_only/protein.npz'))
    out.mkdir()
    genes,predictions,masks,chrom,original,direct=forecasts(folders)
    print('Verified forecasts',len(predictions),flush=True)
    design,hashes=load_design(folders['597'],PROTEIN)
    symbols,times,y=assay(folders['597'],'protein',design,hashes)
    np.testing.assert_array_equal(genes,symbols)
    clock,=np.flatnonzero(times==1440)
    y=y[:,clock]
    panels=dict(matched=masks['matched'],all=np.ones(len(y),bool),
                outside=masks['finite_rna']&~masks['modeled'])
    report=dict(study=644,issued=PREDICTIONS,protein=PROTEIN,code=code,seed=639,panels={})
    for key,mask in panels.items():
        valid=mask & np.isfinite(y)
        print('Scoring',key,int(valid.sum()),flush=True)
        forecast={k:v[valid] for k,v in predictions.items()}
        panel=score_panel(out,key,y[valid],forecast,chrom[valid],original,direct)
        panel['eligible']=int(mask.sum())
        panel['metrics']={k:diagnostics(y[valid],v) for k,v in forecast.items()}
        panel['subgroups']={}
        for label,available in masks.items():
            if label in ('modeled','matched'):
                continue
            for state in (True,False):
                take=valid & (available==state)
                metrics={k:diagnostics(y[take],v[take]) for k,v in predictions.items()} if take.any() else {}
                panel['subgroups'][f'{label}.{state}']=dict(n=int(take.sum()),metrics=metrics)
        report['panels'][key]=panel
    if any(digest(REPO/k)!=v for k,v in code.items()):
        raise RuntimeError('Scorer changed')
    report['files']={f.name:digest(f) for f in sorted(out.iterdir())}
    with (out/'scored.json').open('x') as stream:
        json.dump(report,stream,separators=(',',':'),allow_nan=False)
    print('Scored',digest(out/'scored.json'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analyses',type=Path)
    parser.add_argument('out',type=Path)
    score(**vars(parser.parse_args()))
