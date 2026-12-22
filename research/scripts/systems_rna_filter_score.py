"""Study 722. Assess source-sample prediction on the full historical 703 comparison."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import systems_processing_score as previous
from scripts.systems_feedback_score import (
    REPO, assay, bank, benchmarks, chromosome, coding_catalog, digest, load_design,
    match_at_day, write_report, LATE, RNA, PROTEIN,
)
from scripts.systems_promoters_score import normal_pressure, SEED
from scripts.systems_proteostasis_issue import inventory, ATLAS
from scripts.systems_proteostasis_score import panels, partition, HISTORICAL
from vhcell.systems_field import build_field, losses
from vhcell.systems_source_field import contenders, compare

PLAN = '17f783c09505de0945f0e0c239ff169f2996b1e7eddb80f3e3ab47d56147d465'
PLANS = {717:'f25cae41793cd7724711eddd4fdac2cf0cb11e001939a7413b16cb7a5a1e3bcd',
         719:'cb0d2e59061f5f440b14dc6312de2fdc8ba17c74e01826dd2b0206d21c77b589',
         721:'901fc1a64b3884820567273f79a68f51d751489a436db841588c9dd07d5a55f7'}
METHODS = {
    717:[f'concord_{m}_{k}' for m in ('strict','wide') for k in
         ('main','no_introns','no_exons','no_nuclear','no_order','shuffle','exon_only',
          'equal_prior','uniform','shared','frozen','no_artifact','hold')],
    719:[f'{m}_{k}' for m in ('wide','strict') for k in
         ('filter','no_introns','no_exons','no_peers','no_nuclear','no_local','shuffle',
          'linear','free','equal','direct','continue')],
    721:[f'{m}_{k}{tail}' for m in ('wide','strict') for tail in ('','_tail')
         for k in ('boost','residual','forest')]}
NOMINEES = ('719.wide_filter','717.concord_strict_main')


def appended(kind):
    if kind not in ('rna','protein'):
        raise ValueError('Unknown assay')
    labels = [str(n)+'.'+k for n,roster in METHODS.items() for k in roster]
    return labels if kind=='rna' else labels+[k+'_translated' for k in labels]


def competitors(labels,spec,kind):
    prior = 206 if kind=='rna' else 213
    if labels[prior:]!=appended(kind):
        raise ValueError('Wrong assay roster')
    controls = {k for k in labels if k=='zero' or k.startswith(('701.','721.')) or
                (k.startswith('719.') and k.removesuffix('_translated').split('_')[-1]
                 in ('linear','equal','free','direct'))}
    suffix = '' if kind=='rna' else '_translated'
    return contenders(labels,spec,prior,controls,[nominee+suffix for nominee in NOMINEES])


def check(n,fields,genes,clock):
    np.testing.assert_array_equal(fields['genes'],genes)
    np.testing.assert_array_equal(fields['minutes'],clock)
    np.testing.assert_array_equal(fields['names'],METHODS[n])
    z = fields['rna']
    if (z.shape!=(len(METHODS[n]),len(clock),len(genes))
            or not np.isfinite(z).all() or z[:,0].any()):
        raise ValueError('Ineligible RNA forecast')
    return z


def collect(folders,pins,genes,clock):
    curves = {}
    for study in METHODS:
        root = folders[str(study)]/'issued'
        files = inventory(root,pins[str(study)],['forecasts.npz'])
        packet = json.loads((root/'issued.json').read_bytes())
        if packet['study']!=study or packet['plan']!=PLANS[study]:
            raise ValueError('Forecast plan mismatch')
        if study==721 and packet['parent']!='6f972f8547e27a1465d887eda6b0c80d2190b3c3fe4ada800ce6b00d89b104b6':
            raise ValueError('Wrong control features')
        if study!=721 and packet['nominee']!=METHODS[study][0]:
            raise ValueError('Changed nominee')
        with np.load(files['forecasts.npz']) as f:
            stack = check(study,f,genes,clock)
        for label,curve in zip(METHODS[study],stack,strict=True):
            curves[str(study)+'.'+label] = curve
    return curves


def align(roster,small,values,counts):
    if not set(small)<=set(roster) or len(set(small))!=len(small):
        raise ValueError('Wrong chromosome set')
    loc = [roster.index(key) for key in small]
    v,n = np.zeros((len(roster),values.shape[-1])),np.zeros(len(roster),int)
    v[loc],n[loc] = values,counts
    return v,n


def materialize(folders,pin,pins,genes,clock,kind):
    """Use one assay type at a time to limit memory while reconstructing 703."""
    times = sorted(clock,key=clock.get)
    nuclear = previous.parent
    legacy = previous.read_new(folders['625'],previous.LEGACY,clock,genes)
    promoters = previous.read_promoters(folders['637'],clock,genes)
    coupled = nuclear.earlier.cell(folders['661'],clock,genes)
    added = nuclear.prior.relay(folders['677'],clock,genes,nuclear.RELAY,coupled[nuclear.earlier.NOMINEE])
    core = {**legacy,**promoters,**coupled,**added,
            **nuclear.read_forecasts(folders['685'],nuclear.PIN,685,genes,times)}
    if kind=='rna':
        core.update(nuclear.read_forecasts(folders['686'],nuclear.EMPIRICAL,686,genes,times))
    core.update(previous.read_setpoint(folders['697'],previous.SHARED,genes,times))
    core.update(previous.extend(folders,pin,genes,times)[kind])
    forecasts = {k:{kind:v[kind]} for k,v in core.items()}
    del core,legacy,promoters,coupled,added
    extra = collect(folders,pins,genes,times)
    forecasts.update({k:{kind:v} for k,v in extra.items()})
    if kind=='protein':
        rates = inventory(folders['654']/'issued',previous.BANK['clocks'][0],['priors.npz'])
        with np.load(rates['priors.npz']) as f,np.load(folders['622']/'issued/metadata.npz') as meta:
            np.testing.assert_array_equal(f['genes'],genes)
            half = previous.prepare_clock(meta['protein_half_min'],f,'coupled')
        rate = np.log(2.)/np.where(np.isnan(half),1440.,half)
        for key,z in extra.items():
            forecasts[key+'_translated'] = {kind:previous.direct_protein(z,np.array(times),rate)}
    return forecasts

def assess(dest,key,series,records,labels,field,contests):
    folder = dest/key
    folder.mkdir()
    roster = sorted(set.union(*(set(r[0]) for r in records)))
    values,counts = (np.stack(items) for items in zip(
        *(align(roster,*r) for r in records),strict=True))
    with (folder/'totals.npz').open('xb') as f:
        np.savez_compressed(f,chromosome=roster,series=series,values=values,counts=counts)
    report = dict(genes_by_chromosome=roster,series=series,seed=SEED,
                  totals=digest(folder/'totals.npz'),runs={})
    names,_ = field
    for draws in (16384,65536):
        normal_pressure()
        stats = compare(values,counts,names,len(labels),contests,draws,SEED)
        report['runs'][str(draws)] = stats
        repeat = False
        for model,rows in stats.items():
            for row in rows:
                if row['comparison'] in ('field','new') and row['gain']>0:
                    repeat = True
                if row['comparison'] in ('field','single','zero','historical','controls'):
                    print(key,model,draws,row['comparison'],row['winner'],
                          row['gain_pct'],row['lower_pct_98_75'],row['upper_pct_98_75'],flush=True)
        if not repeat:
            break
    write_report(folder,report)
    return digest(folder/'comparisons.json.gz')


def run_assay(kind,observed,folders,pin,pins,genes,original,clock,chrom,old,masks,out,record):
    normal_pressure()
    new = materialize(folders,pin,pins,genes,clock,kind)
    labels = [*old,*new]
    field = build_field(labels)
    contests = competitors(labels,field[1],kind)
    record['models'][kind] = labels
    unions = ({'OHSU':['GSE152409','GSE282654'],'Weizmann':['GSE33538','GSE53405']}
              if kind=='rna' else {})
    remaining = [k for k in observed if k.endswith('protein')==(kind=='protein')]
    singles = sum(unions.values(),[])
    for key in remaining:
        if key not in singles:
            unions[key] = [key]
    # Issue Kiselev and OHSU first. Each constituent's chromosome totals are
    # reused in its pooled test, including the same available measurements.
    if kind=='rna':
        unions = {'GSE69822':['GSE69822'],**unions}
    for group,keys in unions.items():
        for panel in ('coding','modeled','peers','other'):
            blocks = []
            for key in keys:
                name = key+'_'+panel
                normal_pressure()
                y,p,c = panels(observed[key],genes,original,clock,chrom,old,new,kind,
                               {panel:masks[panel]})[panel]
                roster = sorted(set(c[np.isfinite(y).any(1)]))
                values,sizes = losses(y,p,c,roster,field[1])
                record['coverage'][name] = dict(assigned=len(c),measured=int(np.isfinite(y).any(1).sum()),
                    observations=int(sizes.sum()),minutes=observed[key][1].tolist())
                del p,y,c
                item = (roster,values,sizes)
                record['files'][name] = assess(out,name,[key],[item],labels,field,contests)
                blocks.append(item)
            if len(keys)>1:
                name = group+'_'+panel
                record['files'][name] = assess(out,name,keys,blocks,labels,field,contests)


def score(spec,out):
    if digest(REPO/'docs/repeat_systems_rna_filter_test_plan.md')!=PLAN:
        raise ValueError('Assessment plan changed')
    folders = {k:Path(v) for k,v in spec['folders'].items()}
    pin,pins = spec['pin'],spec['new']
    normal_pressure()
    metadata = inventory(folders['622']/'issued',ATLAS,['metadata.npz'])
    with np.load(metadata['metadata.npz']) as meta:
        genes,chrom = meta['genes'],meta['chromosome']
        original,clock,store = bank(folders,HISTORICAL)
        masks = partition(genes,original,meta)
    catalog = coding_catalog(folders['594'])
    np.testing.assert_array_equal(chrom,[chromosome(catalog[g]) for g in genes])
    old = {k:store[k] for k in benchmarks(store)}
    del store,catalog
    if len(old)!=43:
        raise ValueError('Unexpected benchmark count')
    # Authenticate all three new releases before opening historical outcomes.
    collect(folders,pins,genes,sorted(clock,key=clock.get))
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
    record = dict(study=722,plan=PLAN,issued=dict(pins,controls=pin),assays=assays,
                  models={},files={},coverage={})
    out.mkdir()
    for kind in ('rna','protein'):
        run_assay(kind,observed,folders,pin,pins,genes,original,clock,chrom,old,masks,out,record)
    if len(record['files'])!=44 or len(record['coverage'])!=36:
        raise ValueError('Missing panel')
    write_report(out,record)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    score(json.loads(args.spec.read_bytes()),args.output)
