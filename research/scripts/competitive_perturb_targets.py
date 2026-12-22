"""Recover matched RNA-seq contrasts for all PRnet landmarks using the frozen study normalization."""
import csv
import gzip

from rb_rna_clock import checked, cohort_contrast, matrix, soft_samples
from rb_rna_day5 import SOURCES as DAY5
from rb_rna_lineage import TARGET_HASH


def rna_targets(raw, genes):
    ids={}
    with gzip.open(checked(raw,'Homo_sapiens.gene_info.gz',TARGET_HASH),'rt') as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            if row['#tax_id']=='9606' and row['Symbol'] in genes:
                symbol=row['Symbol']
                if symbol in ids: raise ValueError(f'Multiple GeneIDs for {symbol}')
                ids[symbol]=row['GeneID']
    by_line={}
    with gzip.open(checked(raw,'GSE148265_family.soft.gz',TARGET_HASH),'rt') as stream:
        labels={}
        for block in stream.read().split('^SAMPLE = ')[1:]:
            titles=[line.split(' = ',1)[1] for line in block.splitlines() if line.startswith('!Sample_title = ')]
            if len(titles)!=1 or titles[0] in labels:
                raise ValueError('Ambiguous sample title')
            labels[titles[0]]=block.splitlines()[0]
    for line in ('MCF7','T47D'):
        samples=[labels[line+'_'+suffix] for suffix in ('log phase_untreated','Day_2')]
        features,counts=matrix(raw,'GSE148265_raw_counts_GRCh38.p13_NCBI.tsv.gz',samples,TARGET_HASH)
        observed,_=cohort_contrast(features,counts,1,'median_ratio')
        by_line[(line,48)]={g:observed[i] for g,i in ids.items() if i in observed}
    design=soft_samples(raw,'GSE235350',DAY5)
    samples=[row['accession'] for arm in ('control','palbociclib [1 µM]') for row in design if row['treatment']==arm]
    if len(samples)!=6 or len(set(samples))!=6: raise ValueError('Unexpected day-five design')
    features,counts=matrix(raw,'GSE235350_raw_counts_GRCh38.p13_NCBI.tsv.gz',samples,DAY5)
    observed,_=cohort_contrast(features,counts,3,'median_ratio')
    by_line[('MCF7',120)]={g:observed[i] for g,i in ids.items() if i in observed}
    return by_line
