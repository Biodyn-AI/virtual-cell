"""Study 698. Compare sustained and transient inference on the 44 historical panels."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import systems_elongation_score as parent
from scripts.systems_elongation_issue import BANK
from scripts.systems_setpoint_issue import PLAN as ISSUE_PLAN
from scripts.systems_feedback_score import (
    LATE, RNA, PROTEIN, REPO, assay, bank, benchmarks, chromosome, coding_catalog,
    digest, load_design, match_at_day, metrics, write_report,
)
from scripts.systems_proteostasis_issue import ATLAS, inventory
from scripts.systems_proteostasis_score import HISTORICAL, panels, partition, read_new
from scripts.systems_promoters_score import LEGACY, PIN as PROMOTERS, SEED, read_promoters, normal_pressure
from scripts.systems_transfer_field import duplicates
from vhcell.systems_setpoint import MODES
from vhcell.systems_comparison import averages
from vhcell.systems_field import build_field, losses, _summaries

PLAN = 'dcba3bd2d5a39720fe6f8bfaf02bbc1c585d9cf8900fdd8f1b64879d72b8a0a1'
NOMINEE = '697.setpoint'


def read_setpoint(folder,pin,genes,minutes):
    root = folder/'issued'
    path = inventory(root,pin,['forecasts.npz'])['forecasts.npz']
    record = json.loads((root/'issued.json').read_bytes())
    if (record['study']!=697 or record['plan']!=ISSUE_PLAN or record['parent']!=parent.PIN
            or record['nominee']!=MODES[0] or record['inputs']!={k:v[0] for k,v in BANK.items()}
            or record['precision']['protein']>=.005 or record['precision']['rna']>1.e-11
            or set(record['replay'])!={'log_starts','rna','protein'}
            or max(record['replay'].values())>2.e-11 or tuple(record['modes'])!=MODES
            or max(v['residual'] for v in record['modes'].values())>=1.e-7):
        raise ValueError('Incomplete network release')
    with np.load(path) as f:
        if (not np.array_equal(f['genes'],genes) or not np.array_equal(f['minutes'],minutes)
                or tuple(f['names'])!=MODES):
            raise ValueError('Mismatched forecasts')
        arrays = {k:f[k] for k in ('rna','protein')}
    if any(v.shape!=(len(MODES),len(minutes),len(genes)) or not np.isfinite(v).all()
           or v[:,0].any() for v in arrays.values()):
        raise ValueError('Invalid trajectories')
    return {'697.'+name:{k:v[i] for k,v in arrays.items()} for i,name in enumerate(MODES)}


def contests(names,spec,existing):
    before = set(existing)
    groups = {k:set() for k in ('field','historical','new','own_pairs')}
    empirical = {k for k in names if k.startswith('686.')}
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
                if label in ('field','new','zero','697.no_shared','697.no_durable','empirical'):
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
    if digest(REPO/'docs/repeat_systems_setpoint_test_plan.md')!=PLAN:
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
    existing = roster
    new = read_setpoint(folders['697'],pin,genes,times)
    for k in columns:
        columns[k].update(new)
    roster = {k:[*existing[k],*new] for k in columns}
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
                            '685':parent.PIN,'686':parent.EMPIRICAL,'697':pin},assays=assays,models=roster['rna'],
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
