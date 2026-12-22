"""Freeze and score the pulse readout on the separate lung epithelial recovery study."""
import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path

import numpy as np

from count_shrinkage_withdrawal import count_anchors
from cross_line_withdrawal import counts, hash_file, read, save
from read_tgfb_withdrawal import johnson
from score_withdrawal_persistence import granada_counts
from withdrawal_pulse import ROOT, basis, pulse

PINS={'GSE180067_raw_counts_GRCh38.p13_NCBI.tsv.gz':'ddfff5cb009319128922e5ed9a5f8201938dc7540df45ed36e7694901f748e39',
      'GSE180067_series_matrix.txt.gz':'f2ce57ac55b7951c8e81ffa7bf73a3ffbeb41728dce49e0e680c60c181a2aa03',
      'GSE69667_raw_counts_GRCh38.p13_NCBI.tsv.gz':'0568369fdd641d58801caf844034302e13f5deda807d844d2838190ab26f31e5'}


def cross_fraction(starting, after):
    if starting.shape!=after.shape or starting.ndim!=2 or starting.shape[1]!=2:
        raise ValueError('Expected two replicates for each gene and clock')
    return min(np.arange(33)/32, key=lambda f: np.abs(after[:,::-1]-starting*f).mean())


def same_line_fit(dense, clocks, endpoint, half_lives):
    design=basis(clocks,half_lives)
    later=basis([7],half_lives)[0]
    gram=design.T@design/len(clocks)+np.outer(later,later)+.25*np.eye(len(half_lives))
    rhs=np.asarray(dense)@design/len(clocks)+np.asarray(endpoint)[:,None]*later
    return np.linalg.solve(gram,rhs.T).T


def normalized_libraries(directory, filename, gsms, annotation):
    by_id,by_symbol=defaultdict(set),defaultdict(set)
    with gzip.open(annotation,'rt') as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            if row['status']=='Approved' and row['entrez_id']:
                by_id[row['entrez_id']].add(row['symbol'])
                by_symbol[row['symbol']].add(row['entrez_id'])
    if hash_file(directory/filename)!=PINS[filename]:
        raise ValueError('Changed RNA-seq matrix')
    rows={}
    seen=set()
    with gzip.open(directory/filename,'rt') as stream:
        header=next(stream).rstrip().split('\t')
        if header[0]!='GeneID' or len(header)!=len(set(header)):
            raise ValueError('Ambiguous RNA-seq library axis')
        idx=[header.index(s) for s in gsms]
        totals=np.zeros(len(gsms),dtype=np.int64)
        for line in stream:
            fields=line.rstrip().split('\t')
            gid=fields[0]
            if gid in seen or len(fields)!=len(header):
                raise ValueError('Ambiguous RNA-seq gene axis')
            seen.add(gid)
            value=np.array([int(fields[i]) for i in idx])
            if min(value)<0:
                raise ValueError('Negative count')
            totals+=value
            if min(value)>=10 and len(by_id[gid])==1:
                g=next(iter(by_id[gid]))
                if len(by_symbol[g])==1:
                    rows[g]=value
    return {g:np.log2(v/totals) for g,v in rows.items()},dict(zip(gsms,totals.tolist()))


def freeze(source):
    results=ROOT/'results'
    directory=source/'weakness-rna'
    annotation=source/'tgfb-lab-consensus/Boston-audit-HGNC-complete-set.txt.gz'
    dense,_=normalized_libraries(directory,'GSE69667_raw_counts_GRCh38.p13_NCBI.tsv.gz',
                                 [f'GSM{i}' for i in range(1706458,1706474)],annotation)
    cook=read(results/'cross_line_withdrawal_frozen.json.gz')
    for path,sha in cook['sha256'].items():
        if 'A549_TGFB1_' in path and hash_file(source/'cook'/path)!=sha:
            raise ValueError('Changed Cook donor')
    seed=cook['seeds']['A549']['TGFB1']
    held=counts(source/'cook','A549','TGFB1',False)
    if held['genes']!=seed['genes']:
        raise ValueError('Cook feature axes differ')
    start=np.array(seed['counts'])
    after=np.array(held['counts'])
    eligible=(np.min(start,axis=1)>=10)&(np.min(after,axis=1)>=10)
    x=count_anchors(start[:,0],start[:,2])['shrunk']
    # Previous Cook day-three measurements are legitimate donor data on this study split.
    late=np.log2(after[eligible,-1]/after[:,-1].sum())-np.log2(start[eligible,1]/start[:,1].sum())
    cooked={g:(float(v),float(w)) for g,v,w in zip(np.array(seed['genes'])[eligible],x[eligible],late)}
    mcf7,mcf7_totals,_=granada_counts(directory,annotation)
    mcf7={g:np.log2(v/mcf7_totals) for g,v in mcf7.items()}
    possible=dense.keys()&mcf7.keys()&cooked.keys()
    john=johnson(source/'johnson',possible)['interpolated']
    genes=sorted(possible&john[4][6].keys()&john[10][6].keys())
    m=np.array([mcf7[g] for g in genes])
    seed7=m[:,2:4]-m[:,:2]
    out7=m[:,4:]-m[:,:2]
    beta=cross_fraction(seed7,out7)
    readout=out7.mean(axis=1)
    residual=readout-beta*seed7.mean(axis=1)
    j=np.array([.5*(john[4][6][g]+john[10][6][g]) for g in genes])
    donor=np.array([dense[g] for g in genes]).reshape(len(genes),8,2)
    responses=(donor[:,1:,:]-donor[:,:1,:]).mean(axis=2)
    endpoint=np.array([cooked[g][0] for g in genes])
    forecasts={'untreated':np.zeros(len(genes)),'cook_persistence':endpoint,
               'two_day_abundance':np.log2(1+np.expm1(np.log(2)*endpoint)/8),
               'cook_three_day':np.array([cooked[g][1] for g in genes]),
               'MCF7_recovery':readout, 'MCF10A_recovery':j,'two_cell_mean':.5*(j+readout)}
    times=[.25,.5,1.,1.5,2.,3.,4.]
    for key,halves in (('single_pulse',[2]),('two_pulse',[.5,4])):
        forecasts[key]=pulse(same_line_fit(responses,times,endpoint,halves),halves,6,6)
    forecasts['combined']=(forecasts['two_pulse']+j+readout)/3
    return {'genes':genes,'forecasts':{k:v.tolist() for k,v in forecasts.items()},'MCF7_scalar':float(beta),
            'MCF7_residual':residual.tolist(),'registration_sha256':hash_file(ROOT/'docs/WITHDRAWAL_A549_PLAN.md'),
            'script_sha256':hash_file(Path(__file__)),'source_sha256':PINS,'gene_map_sha256':hash_file(annotation)}


def score(frozen,source):
    study=source/'weakness-rna'
    annotation=source/'tgfb-lab-consensus/Boston-audit-HGNC-complete-set.txt.gz'
    if hash_file(study/'GSE180067_series_matrix.txt.gz')!=PINS['GSE180067_series_matrix.txt.gz']:
        raise ValueError('Changed recipient sample metadata')
    with gzip.open(study/'GSE180067_series_matrix.txt.gz','rt') as stream:
        metadata={r[0]:r[1:] for r in csv.reader(stream,delimiter='\t') if r and r[0] in ('!Sample_title','!Sample_geo_accession')}
    samples=dict(zip(metadata['!Sample_title'],metadata['!Sample_geo_accession']))
    order=[samples[f'RNA-D{d}-R{r}'] for d in [0,6,12] for r in [1,2]]
    if order != [f'GSM{i}' for i in range(5452237,5452243)]:
        raise ValueError('Unrecognized A549 culture identities')
    raw,totals=normalized_libraries(study,'GSE180067_raw_counts_GRCh38.p13_NCBI.tsv.gz',order,annotation)
    native=set(read(ROOT/'results/tgfb_lab_consensus_fit.json.gz')['gains'])
    summaries={}
    for panel,ids in (('all',set(raw)),('native',set(raw)&native)):
        index=[i for i,g in enumerate(frozen['genes']) if g in ids]
        genes=[frozen['genes'][i] for i in index]
        obs=np.array([raw[g] for g in genes])
        start=obs[:,2:4]-obs[:,:2]
        after=obs[:,4:]-obs[:,:2]
        unconditioned={m:float(np.abs(np.array(v)[index]-after.mean(axis=1)).mean()) for m,v in frozen['forecasts'].items()}
        beta=frozen['MCF7_scalar']
        residual=np.array(frozen['MCF7_residual'])[index,None]
        conditional={'untreated':np.zeros_like(start),'persistent':start,'two_day_abundance':np.log2(1+np.expm1(np.log(2)*start)/8),
                     'MCF7_scalar':beta*start,'MCF7_scalar_plus_residual':beta*start+residual/2}
        summaries[panel]={'genes':len(genes),'treatment_only_mae':unconditioned,
                          'cross_replicate_mae':{m:float(np.abs(v-after[:,::-1]).mean()) for m,v in conditional.items()}}
    return {'summary':summaries,'source_sha256':PINS,'library_totals':totals}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['freeze','score'])
    cli.add_argument('source',type=Path)
    cli.add_argument('frozen',type=Path)
    cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    if args.action=='freeze':
        save(args.frozen,freeze(args.source))
    else:
        if args.output is None:
            cli.error('Scoring needs a separate output path')
        fitted=read(args.frozen)
        if fitted['script_sha256']!=hash_file(Path(__file__)) or fitted['registration_sha256']!=hash_file(ROOT/'docs/WITHDRAWAL_A549_PLAN.md'):
            raise ValueError('Changed pre-scoring model or method')
        save(args.output,dict(fit_sha256=hash_file(args.frozen),**score(fitted,args.source)))
