"""Compare sealed MCF10A trajectories to two independent single-cell collections."""
import argparse
from collections import Counter
import csv
import gzip
from math import log2
from pathlib import Path
from statistics import mean

import numpy as np

from score_dusp6_gse282654 import median_ratio_factors
from score_flat90_transfer import RESULTS,read_json,require,save,sha

LABELS=('0h','15h','20h','20h/PI3Ki(15h)','20h/MEKi(15h)','30h','30h/PI3Ki(15h)','30h/MEKi(15h)')
SEAL=RESULTS/'benary_single_cell_forecast_seal.json'
SEAL_SHA='dd8249d072dd2ffe33e58835ded4cafdd6f8d54e66461f6a60bdfacda51514a8'
RAW_SHA='acee5613d43b0d69db728571f0c2819a7d1ee801a1a9f9e5a0e072cff9556437'


def cell_groups(barcodes,assignments,tags,conditions):
    require(len(set(barcodes))==len(barcodes),'Duplicate count column')
    keep=[];groups=[]
    for i,barcode in enumerate(barcodes):
        name=tags.get(assignments.get(barcode))
        if name in conditions:
            keep.append(i);groups.append(conditions.index(name))
    require(set(groups)==set(range(len(conditions))),'Missing singlet group')
    return np.asarray(groups),np.asarray(keep)


def collapse(values,indices,n):
    return np.bincount(indices,weights=values,minlength=n)


def contrast(raw,normalized,treated,ref):
    eligible=all(min(row[treated],row[ref])>=10 for row in raw)
    folds=[log2(row[treated]/row[ref]) if min(row[treated],row[ref])>0 else None for row in normalized]
    return dict(eligible=eligible,replicates=folds,mean=mean(folds) if None not in folds else None)


def mapping(path,left,right,delimiter):
    with gzip.open(path,'rt') as stream:
        reader=csv.DictReader(stream,delimiter=delimiter)
        require(reader.fieldnames==[left,right],'Unexpected source columns')
        pairs=[(r[left],r[right]) for r in reader]
    require(len(dict(pairs))==len(pairs),'Duplicate sample or cell annotation')
    return dict(pairs)


def collection(directory,rep,aliases):
    prefix=f'GSM44228{48+rep}_'
    annotation=directory/(prefix+f'replicate{rep}_sample_annotation.csv.gz')
    metadata=directory/(prefix+f'replicate{rep}_demultiplex_information.tsv.gz')
    matrix=directory/(prefix+f'counts_replicate{rep}.tsv.gz')
    tags=mapping(annotation,'sample','name',',')
    assignments=mapping(metadata,'cell_barcode','sample','\t')
    require(set(tags.values())==set(LABELS)|{'doublet'},'Missing or unexpected condition tag')
    raw={};target_cells={};identities={};ambiguous=set()
    with gzip.open(matrix,'rt') as stream:
        header=stream.readline().rstrip().split('\t')
        require(header[0]=='gene','Unexpected single-cell matrix header')
        barcodes=header[1:]
        groups,keep=cell_groups(barcodes,assignments,tags,LABELS)
        cell_total=np.zeros(len(keep),dtype=np.int64)
        excluded=Counter(assignments.get(b,'unassigned') for i,b in enumerate(barcodes) if tags.get(assignments.get(b)) not in LABELS)
        for line in stream:
            label,counts=line.rstrip('\n').split('\t',1)
            values=np.fromstring(counts,dtype=np.int64,sep='\t')
            require(len(values)==len(barcodes) and min(values)>=0 and label not in raw,'Malformed or repeated count row '+label)
            selected=values[keep]
            raw[label]=collapse(selected,groups,len(LABELS)).astype(np.int64)
            cell_total+=selected
            if label in aliases:
                symbol=aliases[label]
                if symbol in identities:
                    ambiguous.add(symbol)
                identities[symbol]=label;target_cells[symbol]=selected
    require(cell_total.min()>0,'Empty selected cell')
    sizes=np.bincount(groups,minlength=len(LABELS))
    equal={g:collapse(v/cell_total,groups,len(LABELS))/sizes for g,v in target_cells.items() if g not in ambiguous}
    return dict(raw=raw,targets={g:label for g,label in identities.items() if g not in ambiguous},equal=equal,
                info=dict(genes=len(raw),matrix_cells=len(barcodes),annotated_barcodes=len(assignments),singlets=sizes.tolist(),
                          excluded=dict(excluded),ambiguous=sorted(ambiguous),source_sha256={p.name:sha(p) for p in (annotation,metadata,matrix)}))


def score_panel(observed,predictions,roster):
    eligible=[g for g in roster if g in observed and all(v['eligible'] for v in observed[g])]
    reports={}
    for label in ('mean','rep1','rep2'):
        values={g:[v['mean'] if label=='mean' else v['replicates'][int(label[-1])-1] for v in observed[g]] for g in eligible}
        report={}
        for name,curves in predictions.items():
            absolute={g:mean(abs(a-b) for a,b in zip(curves[g],v,strict=True)) for g,v in values.items()}
            report[name]=dict(n=len(absolute),mae=mean(absolute.values()) if absolute else None,
                              wins=sum(error<mean(map(abs,values[g])) for g,error in absolute.items()),gene_mae=absolute)
        reports[label]=report
    return reports


def study(directory):
    require(sha(SEAL)==SEAL_SHA and sha(directory/'GSE147259_RAW.tar')==RAW_SHA,'Forecast or source release changed')
    roster=read_json(RESULTS/'flat90_gupta_stock_freeze.json')
    targets=[*roster['target_ids'],'MYC']
    historical=read_json(RESULTS/'flat90_external_registration.json.gz')['genes']
    aliases={name:g for g in targets for name in (['MYC'] if g=='MYC' else historical[g]['accepted_symbols'])}
    reps=[collection(directory,i,aliases) for i in (1,2)]
    common=sorted(set(reps[0]['raw'])&set(reps[1]['raw']))
    count_rows=[np.concatenate([r['raw'][g] for r in reps]).tolist() for g in common]
    factors=np.asarray(median_ratio_factors(count_rows)).reshape(2,8)
    totals=np.asarray([sum(r['raw'].values()) for r in reps])
    genes=[g for g in targets if all(g in r['targets'] for r in reps)]
    raw={g:[r['raw'][r['targets'][g]].tolist() for r in reps] for g in genes}
    normalized={'median_ratio':{g:raw[g]/factors for g in genes},'library_total':{g:raw[g]/totals for g in genes},
                'equal_cell':{g:[r['equal'][g] for r in reps] for g in genes}}
    models={}
    for variant,record in read_json(SEAL)['models'].items():
        name=f'benary_single_cell_{variant}_tight.json.gz'
        require(sha(RESULTS/name)==record['files'][name],'Sealed model changed')
        models[variant]=read_json(RESULTS/name)
    observations={};summaries={};forecasts={}
    for regime,hours in [('EGF',[15,20,30]),('MEK',[20,30]),('PI3K',[20,30])]:
        arms={'constant':{g:[0.]*len(hours) for g in targets}}
        for variant,model in models.items():
            possibilities={'EGF':['EGF_1.0'],'MEK':['MEK_0.1','MEK_0.0'],'PI3K':['PI3K_0.1','PI3K_0.0','PI3K_basal_0.1']}[regime]
            for arm in possibilities:
                curves={}
                for g in targets:
                    ref=model['prior_nM'][g][0]
                    curves[g]=[log2(model['arms_nM'][arm][g][[15,20,30].index(h)]/
                                (ref if regime=='EGF' else model['arms_nM']['EGF_1.0'][g][[15,20,30].index(h)])) for h in hours]
                arms[variant+'_'+arm]=curves
        forecasts[regime]=arms
        pairs=[(LABELS.index(f'{h}h' if regime=='EGF' else f'{h}h/{regime}i(15h)'),LABELS.index('0h' if regime=='EGF' else f'{h}h')) for h in hours]
        observations[regime]={method:{g:[contrast(raw[g],n[g],t,c) for t,c in pairs] for g in genes} for method,n in normalized.items()}
        summaries[regime]={}
        for method,obs in observations[regime].items():
            grouped={}
            for label,panel in [('broad',roster['target_ids']),('persistent',roster['repeat_misses']),('MYC',['MYC']),('CCNE2',['CCNE2'])]:
                grouped[label]=score_panel(obs,arms,panel)
            summaries[regime][method]=grouped
    return dict(forecast_seal_sha256=SEAL_SHA,raw_tar_sha256=RAW_SHA,script_sha256=sha(Path(__file__)),conditions=LABELS,
                collections=[r['info'] for r in reps],size_factors=factors.tolist(),total_umi=totals.tolist(),
                common_labels=len(common),reference_genes=sum(min(row)>0 for row in count_rows),
                target_labels=[r['targets'] for r in reps],unresolved=sorted(set(targets)-set(genes)),counts=raw,
                forecasts=forecasts,observations=observations,summaries=summaries)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path)
    save(RESULTS/'benary_single_cell_external_score.json.gz',study(cli.parse_args().directory))
