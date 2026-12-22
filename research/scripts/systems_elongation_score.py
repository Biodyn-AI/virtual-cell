"""Study 687. Compare transcript transit and all direct RNA and protein alternatives."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import systems_relay_score as prior
from scripts import systems_site_cell_score as earlier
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
from vhcell.systems_elongation import MODES
from vhcell.systems_comparison import averages
from vhcell.systems_field import build_field, losses, _summaries

PLAN = '935a6dc06ea0d83c52fb40225815bd1188d29c869fe35a182b56d2a3eea26572'
PIN = '9345900545e65c028048b0cfa0c0e87c824880f96137052aa3df90ef9b292188'
EMPIRICAL = 'c8b3ebf19f33c7e74c1f39a523ed3d2fe50ae3fa0dd3de7d3df8f0265586ef7b'
NUCLEAR = 'fb63cd58af42be7669510aab89d0857268d539f3cae33fd32950beff72394e2f'
RELAY = 'd4ea4186012485c761987fa6dc2f37e25d5275114171a27265bd2a51c1a8f6b3'
NOMINEE = '685.elongation'


def read_forecasts(folder,pin,study,genes,minutes):
    root = folder/'issued'
    path = inventory(root,pin,['forecasts.npz'])['forecasts.npz']
    record = json.loads((root/'issued.json').read_bytes())
    if record['study']!=study:
        raise ValueError('Different forecast study')
    with np.load(path) as f:
        if not np.array_equal(f['genes'],genes) or not np.array_equal(f['minutes'],minutes):
            raise ValueError('Forecast alignment')
        names = f['names'].tolist()
        kinds = ('rna','protein') if study==685 else ('rna',)
        arrays = {k:f[k] for k in kinds}
    if (len(set(names))!=len(names) or any(v.shape!=(len(names),len(minutes),len(genes))
                                           or not np.isfinite(v).all() for v in arrays.values())):
        raise ValueError('Invalid forecast packet')
    if study==686:
        if (names[0]!='zero' or arrays['rna'][0].any() or record['methods']!=names
                or record['source']!=NUCLEAR):
            raise ValueError('Bad empirical field')
    elif (names!=list(MODES) or record['nominee']!='elongation'
          or record['inputs']['nuclear']!=NUCLEAR or record['inputs']['relay']!=RELAY
          or record['precision']['protein']>=.005):
        raise ValueError('Bad kinetic field')
    bank = {str(study)+'.'+name:{k:v[i] for k,v in arrays.items()}
            for i,name in enumerate(names) if name!='zero'}
    if study==685:
        for label,scale in [('half',.5),('double',2.)]:
            bank['685.'+label] = {k:v*scale for k,v in bank[NOMINEE].items()}
    return bank


def contests(names,spec,existing):
    before = set(existing)
    groups = {k:set() for k in ('field','literal','historical','matched','own_pairs')}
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
        groups['literal'].add(i)
        if names[i]=='50%:zero+685.double':
            continue
        groups['field'].add(i)
        groups['historical' if a in before and b in before else 'matched'].add(i)
        if a in empirical and b in empirical:
            groups['empirical'].add(i)
    if len(groups['literal'])!=len(groups['field'])+1:
        raise ValueError('Missing structural identity')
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
    if any(r['gain']>0 and r['comparison'] in ('matched','field') for r in rows):
        rows.extend(assess(entries,titles,groups,65536))
    for row in rows:
        if row['comparison'] in ('field','matched','zero','685.no_external','685.no_simulation','empirical'):
            print(row['comparison'],row['winner'],round(row['gain_pct'],6),flush=True)
    return dict(chromosomes=roster,models=labels,seed=SEED,comparisons=rows,
                losses=[dict(counts=n.tolist(),sums=v.tolist()) for v,n in entries])


def score(out,folders,pin):
    if digest(REPO/'docs/repeat_systems_elongation_test_plan.md')!=PLAN or pin!=PIN:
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
    coupled = earlier.cell(folders['661'],clock,genes)
    added = prior.relay(folders['677'],clock,genes,RELAY,coupled[earlier.NOMINEE])
    existing = [*old,*legacy,*promoters,*coupled,*added]
    times = sorted(clock,key=clock.get)
    nuclear = read_forecasts(folders['685'],PIN,685,genes,times)
    empirical = read_forecasts(folders['686'],EMPIRICAL,686,genes,times)
    protein = {**legacy,**promoters,**coupled,**added,**nuclear}
    columns = {'protein':protein,'rna':{**protein,**empirical}}
    roster = {k:[*old,*v] for k,v in columns.items()}
    if len(existing)!=101 or len(roster['rna'])!=145 or len(roster['protein'])!=124:
        raise ValueError('Unexpected cell roster')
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
    groups = {'Weizmann':['GSE33538','GSE53405'],'OHSU':['GSE152409','GSE282654']}
    seen = set.union(*(set(keys) for keys in groups.values()))
    groups.update({key:[key] for key in observed if key not in seen})
    overview = dict(issued={**HISTORICAL,'622':ATLAS,'625':LEGACY,'637':PROMOTERS,'661':earlier.PIN,'677':RELAY,
                            '685':PIN,'686':EMPIRICAL},assays=assays,models=roster['rna'],
                    protein_models=roster['protein'],
                    metrics={},duplicates={},files={},summary={},coverage={})
    out.mkdir()
    def save(name,keys,trials,kind):
        labels,field = roster[kind],fields[kind]
        normal_pressure()
        print(name,flush=True)
        report = summarize_panel(trials,labels,existing,field)
        report['series'] = keys
        folder = out/name
        folder.mkdir()
        write_report(folder,report)
        overview['files'][name] = digest(folder/'comparisons.json.gz')
        overview['summary'][name] = [r for r in report['comparisons']
            if r['comparison'] in labels or r['comparison'] in ('field','own_pairs','historical','matched','literal','empirical')]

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
