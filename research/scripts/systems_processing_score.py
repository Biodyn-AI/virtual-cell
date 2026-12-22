"""Study 703. Evaluate coupled synthesis and removal on the 44 historical panels."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import systems_elongation_score as parent
from scripts.systems_elongation_issue import BANK
from scripts.systems_setpoint_score import read_setpoint
from scripts.systems_processing_issue import PLAN as ISSUE_PLAN, SHARED, STRICT, RNA as SOURCE_RNA
from scripts.systems_site_cell_issue import prepare_clock
from scripts.systems_feedback_score import (
    LATE, RNA, PROTEIN, REPO, assay, bank, benchmarks, chromosome, coding_catalog,
    digest, load_design, match_at_day, metrics, write_report,
)
from scripts.systems_proteostasis_issue import ATLAS, inventory
from scripts.systems_proteostasis_score import HISTORICAL, panels, partition, read_new
from scripts.systems_promoters_score import LEGACY, PIN as PROMOTERS, SEED, read_promoters, normal_pressure
from scripts.systems_transfer_field import duplicates
from vhcell.systems_processing import MODES
from vhcell.systems_elongation import mature
from vhcell.systems_comparison import averages
from vhcell.systems_field import build_field, losses, _summaries

PLAN = 'ad96367a9e17a8253fac1b66ec0e53de70ecb373ab60fcaf5ce0d89e7839d742'
NOMINEE = '699.processing'


PIN = '4cc73f02d6279cd7d2a78ef72b6afcbf5931408a45d9422b16c4bdf6239d603a'
CONTROLS = '3b333d8e499d0132a17d1dc8b718c3fc38939d19a52b7ab61c0951246c167585'


def direct_protein(curve,times,rate):
    """First-order response to a fold-linear interpolation of the empirical RNA."""
    return np.log2(mature(times,np.exp2(curve.T),np.zeros_like(rate),rate,times))


def release(folder,pin,genes,times,study):
    root=folder/'issued'
    path=inventory(root,pin,['forecasts.npz'])['forecasts.npz']
    report=json.loads((root/'issued.json').read_bytes())
    if report['study']!=study or report['plan']!=(ISSUE_PLAN if study==699 else CONTROLS):
        raise ValueError('Wrong source release')
    with np.load(path) as bank:
        np.testing.assert_array_equal(bank['genes'],genes)
        np.testing.assert_array_equal(bank['minutes'],times)
        arrays={k:bank[k] for k in (('rna','protein') if study==699 else ('rna',))}
        labels=bank['names'].tolist()
    if any(v.shape!=(len(labels),len(times),len(genes)) or not np.isfinite(v).all()
           or v[:,0].any() for v in arrays.values()):
        raise ValueError('Malformed source forecast')
    if study==699:
        if (tuple(labels)!=MODES or report['nominee']!=MODES[0] or report['strict']!=STRICT
                or report['parent']!=SHARED or report['rna']!=SOURCE_RNA or report['replay']>1.e-10
                or report['inputs']!={k:v[0] for k,v in BANK.items()}
                or max(report['precision'][k] for k in ('rna','protein'))>=.005):
            raise ValueError('Unverified RNA kinetics')
    else:
        suffix='exon center past shrink fade intron lag proximal distal tree history combine half late'.split()
        if (labels!=[prefix+k for prefix in ('emp_strict_','emp_wide_') for k in suffix]
                or report['source']!=parent.NUCLEAR or report['wide']!=SOURCE_RNA
                or report['strict']!=STRICT or report['methods']!=labels):
            raise ValueError('Wrong empirical field')
    return {f'{study}.'+label:{k:x[i] for k,x in arrays.items()} for i,label in enumerate(labels)}


def extend(folders,pin,genes,times):
    rates=inventory(folders['654']/'issued',BANK['clocks'][0],['priors.npz'])
    atlas=inventory(folders['622']/'issued',ATLAS,['metadata.npz'])
    with np.load(rates['priors.npz']) as f,np.load(atlas['metadata.npz']) as meta:
        np.testing.assert_equal(f['genes'],genes)
        half=prepare_clock(meta['protein_half_min'],f,'coupled')
    rate=np.log(2.)/np.where(np.isnan(half),1440.,half)
    processing=release(folders['699'],PIN,genes,times,699)
    empirical=release(folders['701'],pin,genes,times,701)
    protein={k:{'protein':v['rna']} for k,v in empirical.items()}
    for k,v in empirical.items():
        protein[k+'_translated']={'protein':direct_protein(v['rna'],np.asarray(times),rate)}
    return dict(rna={**processing,**empirical},protein={**processing,**protein})


def contests(names,spec,existing):
    before = set(existing)
    groups = {k:set() for k in ('field','historical','new','own_pairs')}
    empirical = {k for k in names if k.startswith('701.')}
    if empirical:
        empirical.add('zero')
        groups['empirical'] = set()
    for i,(l,r,_) in enumerate(spec):
        a,b = names[l],names[r]
        if NOMINEE in (a,b):
            if l!=r:
                groups['own_pairs'].add(i)
            continue
        groups['field'].add(i)
        groups['historical' if a in before and b in before else 'new'].add(i)
        if a in empirical and b in empirical:
            groups['empirical'].add(i)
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
        table = np.asfortranarray(averages(values[:,:,block],counts,weights))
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


def summarize_panel(trials,labels,existing,field,folder=None,keys=None):
    """Emit fixed-pair intervals without keeping the whole resampling output in RAM."""
    titles,spec = field
    if titles[:len(labels)]!=labels:
        raise ValueError('Mismatched field')
    groups = contests(titles,spec,existing)
    roster = sorted(set.union(*(set(c[np.isfinite(y).any(1)]) for y,p,c in trials)))
    entries = [losses(*trial,roster,spec) for trial in trials]
    keep = set(labels)|set(groups)
    report = dict(chromosomes=roster,models=labels,seed=SEED,series=keys)
    selected = []
    def evaluate(stream):
        repeat = False
        first = True
        for draws in (16384,65536):
            if draws>16384 and not repeat:
                break
            for row in assess(entries,titles,groups,draws):
                label = row['comparison']
                if label in ('new','field') and row['gain']>0:
                    repeat = True
                if label in ('field','new','zero','699.no_introns','699.no_loss','697.setpoint','empirical'):
                    print(label,row['winner'],round(row['gain_pct'],6),flush=True)
                if label in keep or stream is None:
                    selected.append(row)
                if stream is not None:
                    if not first:
                        stream.write(',')
                    stream.write(json.dumps(row,separators=(',',':'),allow_nan=False))
                    first = False
    if folder is None:
        evaluate(None)
    else:
        folder.mkdir()
        path = folder/'comparisons.json.gz'
        with gzip.open(path,'xt',compresslevel=2) as stream:
            stream.write(json.dumps(report)[:-1]+',"comparisons":[')
            evaluate(stream)
            stream.write('],"losses":[')
            for i,(v,n) in enumerate(entries):
                if i:
                    stream.write(',')
                stream.write('{"counts":'+json.dumps(n.tolist())+',"sums":[')
                for j,chrom in enumerate(v):
                    if j:
                        stream.write(',')
                    stream.write(json.dumps(chrom.tolist(),allow_nan=False))
                stream.write(']}')
            stream.write(']}')
        print('Saved',digest(path),flush=True)
    return dict(**report,comparisons=selected)


def score(out,folders,pin):
    if digest(REPO/'docs/repeat_systems_processing_test_plan.md')!=PLAN:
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
    coupled = parent.earlier.cell(folders['661'],clock,genes)
    added = parent.prior.relay(folders['677'],clock,genes,parent.RELAY,coupled[parent.earlier.NOMINEE])
    existing = [*old,*legacy,*promoters,*coupled,*added]
    times = sorted(clock,key=clock.get)
    nuclear = parent.read_forecasts(folders['685'],parent.PIN,685,genes,times)
    empirical = parent.read_forecasts(folders['686'],parent.EMPIRICAL,686,genes,times)
    protein = {**legacy,**promoters,**coupled,**added,**nuclear}
    columns = {'protein':protein,'rna':{**protein,**empirical}}
    roster = {k:[*old,*v] for k,v in columns.items()}
    if len(existing)!=101 or len(roster['rna'])!=145 or len(roster['protein'])!=124:
        raise ValueError('Unexpected cell roster')
    network = read_setpoint(folders['697'],SHARED,genes,times)
    existing = {k:[*roster[k],*network] for k in columns}
    new = extend(folders,pin,genes,times)
    for k in columns:
        columns[k].update(network)
        columns[k].update(new[k])
    roster = {k:[*existing[k],*new[k]] for k in columns}
    if len(roster['rna'])!=206 or len(roster['protein'])!=213:
        raise ValueError('Missing source or translation variant')
    fields = {k:build_field(v) for k,v in roster.items()}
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
    groups = {'GSE69822':['GSE69822'],'OHSU':['GSE152409','GSE282654'],
              'Weizmann':['GSE33538','GSE53405']}
    seen = set.union(*(set(keys) for keys in groups.values()))
    groups.update({key:[key] for key in observed if key not in seen})
    overview = dict(issued={**HISTORICAL,'622':ATLAS,'625':LEGACY,'637':PROMOTERS,'661':parent.earlier.PIN,'677':parent.RELAY,
                            '685':parent.PIN,'686':parent.EMPIRICAL,'654':BANK['clocks'][0],
                            '697':SHARED,'699':PIN,'701':pin},assays=assays,models=roster['rna'],
                    protein_models=roster['protein'],
                    metrics={},duplicates={},files={},summary={},coverage={})
    out.mkdir()
    def save(name,keys,trials,kind):
        labels,field = roster[kind],fields[kind]
        normal_pressure()
        print(name,flush=True)
        folder = out/name
        report = summarize_panel(trials,labels,existing[kind],field,folder,keys)
        overview['files'][name] = digest(folder/'comparisons.json.gz')
        overview['summary'][name] = report['comparisons']

    for group,keys in groups.items():
        blocks = {}
        for k in keys:
            kind = 'protein' if k.endswith('protein') else 'rna'
            labels = roster[kind]
            blocks[k] = panels(observed[k],genes,original,clock,chrom,old,columns[kind],kind,masks)
            for panel,trial in blocks[k].items():
                name = k+'_'+panel
                mask = np.isfinite(trial[0])
                overview['metrics'][name] = metrics(trial,labels,observed[k][1])
                overview['duplicates'][name] = duplicates(labels,trial[1])
                overview['coverage'][name] = dict(assigned=len(mask),measured=int(mask.any(1).sum()),
                    observations=int(mask.sum()),minutes=observed[k][1].tolist())
                save(name,[k],[trial],kind)
        if len(keys)>1:
            for panel in masks:
                save(group+'_'+panel,keys,[blocks[k][panel] for k in keys],'rna')
    write_report(out,overview)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    run = json.loads(args.spec.read_bytes())
    score(args.output,{k:Path(v) for k,v in run['folders'].items()},run['pin'])
