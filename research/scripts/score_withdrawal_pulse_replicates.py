"""Audit the locked MCF10A pulse against the individual Johnson biological replicates."""
import argparse
import csv
from collections import defaultdict
import gzip
from pathlib import Path

import numpy as np

from cross_line_withdrawal import hash_file, read, save
from score_tgfb_withdrawal import SOURCES
from withdrawal_pulse import ROOT, forecasts


def review(directory, fit):
    source = directory / 'johnson'
    for logical, expected in SOURCES.items():
        if logical.startswith('johnson/') and hash_file(directory / logical) != expected:
            raise ValueError('Changed Johnson input')
    samples = {}
    for path in sorted(source.glob('*_series_matrix.txt.gz')):
        with gzip.open(path, 'rt') as stream:
            meta={r[0]:r[1:] for r in csv.reader(stream,delimiter='\t') if r and r[0] in ('!Sample_title','!Sample_geo_accession')}
        samples.update(zip(meta['!Sample_title'], meta['!Sample_geo_accession']))
    ids, symbols=defaultdict(set),defaultdict(set)
    with gzip.open(source/'GSE145850_Rep2_FPKM.txt.gz','rt') as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            ids[row['Gene_ID']].add(row['Gene_Symbol'])
            symbols[row['Gene_Symbol']].add(row['Gene_ID'])
    with gzip.open(source/'GSE145850_raw_counts_GRCh38.p13_NCBI.tsv.gz','rt') as stream:
        reader=csv.reader(stream,delimiter='\t')
        header=next(reader)[1:]
        if len(set(header))!=31 or set(header)!=set(samples.values()):
            raise ValueError('Invalid replicate mapping')
        offsets={k:header.index(v) for k,v in samples.items()}
        count=[]
        geneids=[]
        for gid,*fields in reader:
            count.append([int(x) for x in fields])
            geneids.append(gid)
    counts=np.array(count)
    unique={next(iter(v)):i for i,gid in enumerate(geneids) for v in [ids[gid]]
            if len(v)==1 and len(symbols[next(iter(v))])==1}
    # Size factors for the sensitivity are computed over all genes positive in all 31 libraries.
    positive=counts.min(axis=1)>0
    log_counts=np.log2(counts[positive])
    median_factors=np.median(log_counts-log_counts.mean(axis=1,keepdims=True),axis=0)
    library={'total':np.log2(counts.sum(axis=0)),'median_ratio':median_factors}
    native=set(read(ROOT/'results/tgfb_lab_consensus_fit.json.gz')['gains'])
    index={g:i for i,g in enumerate(fit['genes'])}
    summaries={}
    for on in (4,10):
        conds={'0':f'{on}dTGFB'}
        prefix='4TGFB' if on==4 else '10dTGFB'
        conds.update({str(d):f'{prefix}_{d}dwithdrawn' for d in (2,4,6,10)})
        columns=[offsets[f'{t}_Rep{r}'] for t in [*conds.values(),'Untreated_D2','Untreated_D20'] for r in (1,2)]
        eligible={g for g in set(unique)&set(index) if counts[unique[g],columns].min()>=10}
        for key,panel in [('all',eligible),('native',eligible&native)]:
            genes=sorted(panel)
            rows=[unique[g] for g in genes]
            predidx=[index[g] for g in genes]
            for off in (2,4,6,10):
                f=forecasts(fit,on,off)
                w=(on+off-2)/18
                for norm, factor in library.items():
                    normalized=np.log2(counts[rows][:,columns])-factor[columns]
                    offsets_local={n:i for i,n in enumerate(columns)}
                    truths=[]
                    for rep in (1,2):
                        def relative(title):
                            return normalized[:,offsets_local[offsets[f'{title}_Rep{rep}']]]
                        truths.append(relative(conds[str(off)])-((1-w)*relative('Untreated_D2')+w*relative('Untreated_D20')))
                    for measure,truth in [('rep1',truths[0]),('rep2',truths[1]),('paired_average',np.mean(truths,axis=0))]:
                        methods={m:float(np.abs(f[m][predidx]-truth).mean()) for m in ('untreated','single_pulse','two_pulse')}
                        summaries.setdefault(norm,{}).setdefault(key,{}).setdefault(measure,{}).setdefault(on,{})[off]=methods
    mae={norm:{key:{rep:{m:float(np.mean([np.mean([rec[m] for rec in t.values()]) for t in years.values()]))
                         for m in ('untreated','single_pulse','two_pulse')} for rep,years in measures.items()}
               for key,measures in panels.items()} for norm,panels in summaries.items()}
    prior=read(ROOT/'results/withdrawal_pulse_transfer.json.gz')['studies']['Johnson']['groups']['recovery']
    for panel in ('all','native'):
        for m, v in mae['total'][panel]['paired_average'].items():
            if abs(v-prior[panel]['frozen'][m])>1e-10:
                raise ValueError('Raw replicate reconstruction disagrees with the earlier paired assessment')
    return {'mae':mae,'clock_mae':summaries,'median_ratio_genes':int(positive.sum())}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sources',type=Path)
    cli.add_argument('fit',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    save(args.output,dict(review(args.sources,read(args.fit)),fit_sha256=hash_file(args.fit)))
