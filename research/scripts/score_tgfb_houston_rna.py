"""Score Houston RNA trajectories using time- and chemistry-matched original SRA libraries."""
import argparse
import csv
import gzip
from math import log2
from pathlib import Path
from statistics import mean

import numpy as np

from quantify_tgfb_houston_rna import LIBRARIES, author_barcodes
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha
from score_tgfb_smad_rna import normalize_counts

NATIVE = RESULTS/'tgfb_emt_myc_native_forecast.json.gz'
CONSENSUS = RESULTS/'tgfb_lab_consensus_native_forecast.json.gz'
IDENTITY = RESULTS/'lyon_emt_state_forecast.json.gz'
FORECASTS = {
    NATIVE: '805ab41ae639fbd32d4873479797f579707606f1dd75845a5546b06bfed350a2',
    CONSENSUS: '2f314f06f7769163c367872c0a88fed8aaa6c161fea5800e8e5c284057d86cd6',
    IDENTITY: 'c79a5e6f74b9510018170e118715c64ed5d767c42ab73b2b838a9b0991804a02',
}


def barcode_coverage(paths, barcodes, umi):
    """Audit how many published cells actually contributed to each physical extraction block."""
    sequences={v.encode() for v in barcodes}
    blocks=[]
    for path in paths:
        seen=set()
        with gzip.open(path,'rb') as stream:
            for line in stream:
                require(line.startswith(b'@'), 'Invalid barcode FASTQ header')
                seq=stream.readline().rstrip()
                if seq[:16] in sequences and len(seq)>=16+umi and set(seq[16:16+umi])<=set(b'ACGT'):
                    seen.add(seq[:16])
                stream.readline()
                stream.readline()
        blocks.append(seen)
    return dict(per_block=[len(v) for v in blocks],union=len(set.union(*blocks)),
                all_blocks=len(set.intersection(*blocks)))


def verify_full_coverage(quarters, source_spots):
    """Require each physical source spot exactly once, including internal batch boundaries."""
    next_spot = 1
    for quarter in quarters:
        require(quarter['first'] == next_spot and quarter['spots'] == quarter['last'] - next_spot + 1,
                'Incomplete physical quarter')
        for segment in quarter['segments']:
            require(segment['first'] == next_spot and segment['last'] >= next_spot and
                    segment['spots'] == segment['last'] - next_spot + 1, 'Missing or repeated interval')
            next_spot = segment['last'] + 1
        require(next_spot == quarter['last'] + 1, 'Incomplete quarter boundary')
    require(next_spot == source_spots + 1, 'Incomplete original library')


def check_nested_counts(*depths):
    """All central sample intervals are nested in the complete physical spot range."""
    totals={}
    for unit in ('reads','umi'):
        for shallow,deeper in zip(depths,depths[1:]):
            require(all(n<=deeper[unit].get(g,0) for g,n in shallow[unit].items()),
                    'A deeper library lost reads or unique molecules from a nested sample')
        totals[unit]=[sum(row[unit].values()) for row in depths]
    return totals


def observed_fold(control, treated, control_scale, treated_scale):
    if min(control,treated)<10:
        return None
    return log2((treated/treated_scale+.5)/(control/control_scale+.5))


def verify_bulk_column_conflict(root):
    """Test the apparent day-six bulk contrast without assigning either ambiguous column to TGFβ."""
    def keyed(filename):
        with (root/filename).open(encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        table = {row['genes']:row for row in rows}
        require(len(rows)==len(table), 'Repeated bulk gene identity')
        return table
    joint, thymidine, combined = (keyed(name) for name in ('mmc3.csv','mmc2.csv','mmc4.csv'))
    require(joint.keys()==thymidine.keys()==combined.keys(), 'Different gene domains in Houston supplements')
    fields=('logFC','logCPM','F','PValue','FDR','SignedFDR')
    matched = {suffix:{field:sum(joint[g][field+suffix]==table[g][field] for g in joint) for field in fields}
               for suffix,table in (('.x',thymidine),('.y',combined))}
    require(all(v['logFC']==len(joint) for v in matched.values()),'Changed duplicate bulk columns')
    figure_counts={'A_TGF_vehicle':[1582,1895,485,847], 'B_combined_vehicle':[3007,3538,971,1633]}
    counts={}
    markers={}
    for suffix in ('.x','.y'):
        column=[(float(v['logFC'+suffix]),float(v['FDR'+suffix])) for v in joint.values()]
        counts[suffix]={str(q):[sum(p<q and sign*fold>minimum for fold,p in column)
                                for minimum in (0,1) for sign in (-1,1)] for q in (.01,.05)}
        markers[suffix]={g:float(joint[g]['logFC'+suffix]) for g in ('FN1','POSTN','KRT13','KRT14')}
    require(all(values!=figure_counts['A_TGF_vehicle'] for column in counts.values() for values in column.values()),
            'Houston bulk evidence changed; review figure and caption')
    return dict(genes=len(joint),exact_matches=matched,figure_counts=figure_counts,
                candidate_counts=counts,nonpanel_marker_log2=markers,
                sources={n:sha(root/n) for n in ('mmc2.csv','mmc3.csv','mmc4.csv','houston2025.pdf')})


def score(root, deep, full=False):
    require(all(sha(path)==digest for path,digest in FORECASTS.items()), 'Changed sealed forecasts or identities')
    native, consensus, identity = map(read_json,(NATIVE,CONSENSUS,IDENTITY))
    two_study=None
    if full:
        revision=RESULTS/'tgfb_two_study_remainder_forecast.json.gz'
        require(sha(revision)=='5e050cdf2efb394046043ffe282e56c2ec9734f87a40e4be31b143543980da10',
                'Changed sealed two-study remaining-gene forecast')
        two_study=read_json(revision)
    early_only=deep or full
    folder=root/'full' if full else root/'deep' if deep else root
    paths={a:folder/a/'quantification.json.gz' for a in LIBRARIES if not early_only or LIBRARIES[a][1]==2}
    counts={a:read_json(p) for a,p in paths.items()}
    for a,q in counts.items():
        require(q['accession']==a and (q['day'],q['batch'])==LIBRARIES[a][:2] and
                len(q['audits'])==4,
                'Physical library or depth mismatch')
        if full:
            verify_full_coverage(q['audits'], q['source_spots'])
            shallow=read_json(root/a/'quantification.json.gz')['counts']['-1']
            deeper=read_json(root/'deep'/a/'quantification.json.gz')['counts']['-1']
            q['nested_readback']=check_nested_counts(shallow,deeper,q['counts']['-1'])
        else:
            require(q['spots_per_block']==(1000000 if deep else 250000),'Changed sampled block depth')
    for a,q in counts.items():
        if full:
            continue
        folder=paths[a].parent
        bc=author_barcodes(root/'sd01.xlsx',q['day'],q['batch'])
        q['barcode_coverage']=barcode_coverage([folder/str(i)/'barcode.fq.gz' for i in range(1,5)],bc,q['umi_length'])
    accessions=list(counts)
    groups={'panel':sorted(set(identity['target_ids'])-{'MYC'}),'historical':consensus['historical'],
            'remainder':consensus['remainder'],'MYC':['MYC']}
    forecasts={}
    for day,batch,_ in LIBRARIES.values():
        if not day or (early_only and batch==1):
            continue
        t=native['minutes'].index(day*1440)
        forecasts[str(day)]={}
        for gene in identity['target_ids']:
            row={'constant':0.,'native_weighted':native['predictions']['weighted'][gene][t],
                 'native_EMT_MYC':native['predictions']['EMT_MYC'][gene][t]}
            if gene=='MYC':
                row['native_consensus']=consensus['MYC'][str(day)]['native_consensus']
            else:
                preds=consensus['days'][str(day)][gene]
                row.update(reduced_consensus=preds['reduced_consensus'],native_consensus=preds['native_consensus'])
                if full:
                    row['reduced_two_study']=two_study['reduced'][str(day)][gene]
            forecasts[str(day)][gene]=row
    outcomes={}
    for omitted in (-1,0,1,2,3):
        for unit in ('reads','umi'):
            pseudobulk=[counts[a]['counts'][str(omitted)][unit] for a in accessions]
            ids=sorted(set.union(*(set(x) for x in pseudobulk)))
            matrix=np.array([[p.get(ensembl,0) for p in pseudobulk] for ensembl in ids],dtype=np.int64)
            sizes=matrix.sum(axis=0)
            for norm in ('whole_library','median_ratio'):
                scales=sizes/sizes.mean() if norm=='whole_library' else normalize_counts(matrix,norm)[1]
                days={}
                positions={v:i for i,v in enumerate(ids)}
                for ti,accession in enumerate(accessions):
                    day,batch,_=LIBRARIES[accession]
                    if day==0:
                        continue
                    ci=next(i for i,a in enumerate(accessions) if LIBRARIES[a][:2]==(0,batch))
                    observations={}
                    for gene,ensembl in identity['target_ids'].items():
                        if ensembl in positions:
                            row=matrix[positions[ensembl]]
                            y=observed_fold(int(row[ci]),int(row[ti]),scales[ci],scales[ti])
                            if y is not None:
                                observations[gene]=dict(log2=y,control=int(row[ci]),treated=int(row[ti]))
                    panels={}
                    for group,genes in groups.items():
                        measured=[g for g in genes if g in observations]
                        if measured:
                            models=forecasts[str(day)][measured[0]].keys()
                            panels[group]=dict(n=len(measured),mae={m:mean(abs(forecasts[str(day)][g][m]-observations[g]['log2'])
                                                                      for g in measured) for m in models})
                        else:
                            panels[group]=dict(n=0,mae={})
                    days[str(day)]=dict(control_run=accessions[ci],treated_run=accession,
                                        observations=observations,panels=panels)
                name=f'{unit}_{norm}_{omitted}'
                outcomes[name]=dict(days=days,library_totals=dict(zip(accessions,map(int,sizes))),
                                    scale=dict(zip(accessions,map(float,scales))))
                if not early_only and omitted==-1:
                    i,j=accessions.index('SRR13606307'),accessions.index('SRR13606306')
                    shifts={}
                    for gene,ensembl in identity['target_ids'].items():
                        if ensembl in positions:
                            row=matrix[positions[ensembl]]
                            change=observed_fold(int(row[i]),int(row[j]),scales[i],scales[j])
                            if change is not None:
                                shifts[gene]=change
                    outcomes[name]['untreated_v2_over_v3']=dict(gene_log2=shifts,groups={
                        group:mean(abs(shifts[gene]) for gene in genes if gene in shifts)
                        for group,genes in groups.items() if set(genes).intersection(shifts)})
    return dict(study='PRJNA698642',**({'full_depth_plan_sha256':sha(ROOT/'docs/TGFB_HOUSTON_FULL_DEPTH_PLAN.md'),'two_study_forecast_sha256':sha(revision)} if full else {}),forecast_sha256={p.name:v for p,v in FORECASTS.items()},
                plan_sha256=sha(ROOT/'docs/TGFB_HOUSTON_RNA_PLAN.md'),libraries={a:{**{k:v for k,v in q.items()
                           if k!='counts'},'quantification_sha256':sha(paths[a])} for a,q in counts.items()},
                bulk_table_audit=verify_bulk_column_conflict(root),groups=groups,forecasts=forecasts,outcomes=outcomes)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    modes=cli.add_mutually_exclusive_group()
    modes.add_argument('--deep',action='store_true')
    modes.add_argument('--full',action='store_true')
    args=cli.parse_args()
    variant='full' if args.full else 'deep' if args.deep else 'transfer'
    out=RESULTS/f'tgfb_houston_rna_{variant}.json.gz'
    save(out,score(args.source,args.deep,args.full))
