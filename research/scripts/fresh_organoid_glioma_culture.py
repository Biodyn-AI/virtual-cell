"""Convert independently acquired non-targeting glioblastoma culture RNA into historical predictor inputs."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from f147t_colon_forecast import expression_axis
from organoid_trplet import digest

STUDY='2026-12-05-fresh-glioma'


def exon_union_length(intervals):
    start,end=sorted(intervals)[0];total=0
    for left,right in sorted(intervals)[1:]:
        if left>end+1:total+=end-start+1;start,end=left,right
        else:end=max(end,right)
    return total+end-start+1


def normalized_abundance(counts,lengths):
    counts=np.asarray(counts,dtype=float);lengths=np.asarray(lengths,dtype=float)
    if counts.ndim!=2 or len(lengths)!=counts.shape[0] or np.any(lengths<=0) or not np.isfinite(counts).all() or np.any(counts<0):
        raise ValueError('Each count row needs a positive reference length')
    rates=counts/lengths[:,None]
    if np.any(rates.sum(0)<=0):raise ValueError('Empty library')
    return rates*(1e6/rates.sum(0))


def gene_lengths(path):
    loci=defaultdict(set);exons=defaultdict(list);symbols={};ambiguous=set()
    with gzip.open(path,'rt') as handle:
        for line in handle:
            if line.startswith('#'):continue
            row=line.split('\t',8)
            if row[2]!='exon':continue
            attrs=dict(re.findall(r'(gene_id|gene_name) "([^"]+)"',row[8]));identifier=attrs['gene_id'].split('.')[0]
            loci[identifier].add((row[0],row[6]));exons[identifier].append((int(row[3]),int(row[4])))
            symbol=attrs.get('gene_name',identifier)
            if identifier in symbols and symbols[identifier]!=symbol:ambiguous.add(identifier)
            symbols[identifier]=symbol
    return {gene:(symbols[gene],exon_union_length(xs)) for gene,xs in exons.items() if len(loci[gene])==1 and gene not in ambiguous}


def scrambles(meta):
    groups={}
    for block in meta.replace('\r','').split('^SAMPLE = ')[1:]:
        title=re.search(r'^!Sample_title = (.+)',block,re.M).group(1)
        if 'scrambled control' in title:
            sample=title.split()[0];column=re.search(r'^!Sample_description = ([A-Z]\d+)\s*$',block,re.M).group(1)
            groups.setdefault(sample,[]).append(column)
    if set(groups)!={'G411','G523'} or any(len(v)!=3 for v in groups.values()):raise ValueError('Unexpected independent culture RNA roster')
    return groups


def prepare(root):
    a=root/'analyses'; study=a/STUDY;source=root/'source-archives'/STUDY
    if (study/'culture_queries.npz').exists() or any(source.glob('assay_*')):raise ValueError('The culture RNA bank is already frozen or outcomes are present')
    with np.load(a/'2026-11-30-organoid-fitness/org_inputs.npz') as b:
        required=b['genes'];median=np.exp2(np.median(b['expr'][~b['held']],axis=0).astype(float))-1
    annotation=pd.read_csv(root/'source-archives/organoid-fitness-published/Homo_sapiens.gene_info.gz',sep='\t',usecols=['Symbol','Synonyms','dbXrefs'])
    ids=[];profiles=[];rows=[]
    cases=[(75,'GSE128255_counts.csv.gz',',',scrambles((source/'GSE128255_gsm.txt').read_text())),
           (87,'GSE290575_G549_counts.tsv.gz','\t',{'G549':['AAVS1_R1','AAVS1_R2','AAVS1_R3','AAVS1_R4']})]
    for release,source_name,separator,groups in cases:
        reference=source/f'GRCh37.{release}.gtf.gz';lengths=gene_lengths(reference);frame=pd.read_csv(source/source_name,sep=separator,index_col=0)
        if release==75:frame=frame[frame.index.str.match(r'^ENSG[0-9]+$')]
        if not frame.index.is_unique:raise ValueError('Duplicated RNA count index')
        if release==87:
            symbols=defaultdict(list)
            for gene,(symbol,_) in lengths.items():symbols[symbol].append(gene)
            names=[k for k in frame.index if len(symbols[k])==1];stable=[symbols[k][0] for k in names]
        else:
            names=[k for k in frame.index if k in lengths];stable=names
        gene_names=[lengths[k][0] for k in stable];length=np.array([lengths[k][1] for k in stable])
        positions,how=expression_axis(required,gene_names,stable,annotation);covered=positions>=0
        if covered.mean()<.85:raise ValueError('Too few covered predictors for independently obtained bulk culture RNA')
        for donor,columns in groups.items():
            counts=frame.loc[names,columns].values;fraction=counts.sum(0)/frame[columns].sum(0).to_numpy()
            if min(fraction)<.90:raise ValueError('Insufficient fractions of gene counts linked to an exon length')
            relative=normalized_abundance(counts,length);average=relative.mean(1);profile=median.copy();profile[covered]=average[positions[covered]]
            ids.append('culture_'+donor);profiles.append(profile)
            rows.append(dict(donor=donor,replicate_columns=columns,reference=reference.name,reference_sha256=digest(reference),
                             source=source_name,source_sha256=digest(source/source_name),assigned_count_fraction=fraction.tolist(),
                             counted_input_rows=len(frame),matched_source_rows=len(stable),mapped_model_features=int(covered.sum()),missing_input=required[~covered].tolist(),
                             min_replicate_spearman=float(pd.DataFrame(relative).corr(method='spearman').values.min())))
    np.savez_compressed(study/'culture_queries.npz',genes=required,tpm=np.stack(profiles),ids=ids,tissues=np.repeat('CNS/Brain',len(ids)))
    (study/'culture_queries.json').write_text(json.dumps(dict(sha256=digest(study/'culture_queries.npz'),profiles=rows),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();prepare(args.root)
