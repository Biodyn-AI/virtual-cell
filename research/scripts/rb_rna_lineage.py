"""Carry a donor-calibrated two-stage RNA production law to new cells and longer clocks."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from fit_palbo_rna_synthesis import serial_fraction
from hms48_source import digest
from lineage_clock import load, save
from rb_rna_clock import checked, cohort_contrast, soft_samples, summary, REFERENCE_HASH
from score_flat90_transfer import read_json

TARGET_HASH = {
    'GSE148265_family.soft.gz':'1dad7b77f530bc5f5a51d966fff64139721cfc22e23e22d347503951d4be7878',
    'GSE148265_raw_counts_GRCh38.p13_NCBI.tsv.gz':'213846aee1ed3dcc7f1092ec3dd2541113cb233b7917cfecf93766433899c264',
    'Homo_sapiens.gene_info.gz':'404d6631da530a97d5b8c601953a78bc0b97af1249d51f606a9d1875e33c55fc',
}
PRIOR = {'rb_rna_clock_frozen.json.gz':'f595bf13eee54227d153c6d9665f70102648faae7fe4f03c6a10f71267d6d025',
         'rb_rna_clock_scores.json.gz':'42469666e8bfa4f692d33e0ec9dfbe543e46ab44b88e7cd6c6dbe686d60beb62'}
DAYS=(2,7,10,14)


def production_stages(early,late,half_life):
    k24,k48=[serial_fraction(t,half_life) for t in (24.,48.)]
    initial = np.clip(1.+(2.**early-1.)/k24,1/16,16.)
    final = np.clip(initial+(2.**late-1.-(initial-1.)*k48)/k24,1/16,16.)
    return initial,final


def two_stage_fold(initial,final,hours,half_life):
    first = (initial-1.)*serial_fraction(hours,half_life)
    second = (final-initial)*serial_fraction(max(0.,hours-24.),half_life)
    return float(np.log2(1.+first+second))


def t47d_donor(raw):
    samples=soft_samples(raw,'GSE99116')
    labels=[s['title'] for drug,dose in [('Control','0 uM'),('Palbociclib','0.3 uM')] for s in samples
            if s['time']=='24 hr' and s['cell line']=='T47D' and s['agent']==drug and s['dose']==dose]
    if labels!=['T47D_Control_0_24','T47D_Palbociclib_0.3_24']:
        raise ValueError('Unexpected T47D donor libraries')
    output={}
    with gzip.open(checked(raw,'GSE99116_RPKM_acute.csv.gz'),'rt') as stream:
        reader=csv.reader(stream)
        header=next(reader)
        ids=[header.index(x) for x in labels]
        for row in reader:
            a,b=[float(row[i]) for i in ids]
            if min(a,b)>=1:
                output[row[0]]=float(np.log2((b+.1)/(a+.1)))
    return output


def freeze(raw,refs):
    source=load(checked(refs,'rb_rna_clock_scores.json.gz',PRIOR))['panels']
    previous=load(checked(refs,'rb_rna_clock_frozen.json.gz',PRIOR))['forecasts']['0.5']['genes']
    fit=read_json(checked(refs,'palbociclib_gene_synthesis_fit.json.gz',REFERENCE_HASH))['genes']
    ids={**read_json(checked(refs,'flat90_gupta_stock_freeze.json',REFERENCE_HASH))['target_ids'],'MYC':'ENSG00000136997'}
    t47=t47d_donor(raw)
    training=[source[k]['median_ratio']['genes'] for k in ('GSE145316_WT','GSE341330_WT')]
    grouped={}
    for line in ('MCF7','T47D','CAMA1'):
        forecasts={}
        for g,r in previous.items():
            p=r['forecast']
            # If a training study is below threshold use the independent 24h donor for that slot.
            donor_a,donor_b=[v[g]['observed'] if g in v else p['genentech_24'] for v in training]
            consensus=(donor_a+donor_b)/2
            center=float(np.log2((2.**donor_a+2.**donor_b)/2))
            robust=[donor_a,donor_b,p['genentech_24'],p['genentech_interpolation']]
            half_life=fit[g]['half_minutes']/60
            early=p['hafner_24']
            matched=t47.get(ids[g],early) if line=='T47D' else early
            original,late=production_stages(early,center,half_life)
            first=production_stages(matched,center,half_life)[0] if matched!=early else original
            rules={**p,'wt_donor_025':donor_a,'wt_donor_05':donor_b,'mean_48h':consensus,
                   'four_mean':float(np.mean(robust)),'four_median':float(np.median(robust)),
                   'matched_early':matched,'line_shift':consensus+matched-early,
                   'half_line_shift':consensus+(matched-early)/2,'early_late_average':(matched+consensus)/2,
                   'two_stage_day2_fixed':two_stage_fold(first,late,48.,half_life)}
            forecasts[g]=dict(early_source=('T47D' if line=='T47D' and ids[g] in t47 else 'MCF7'),
                              flat_parent=fit[g]['shrunk']==1.,production=[float(first),float(late)],
                              by_day={str(d):{**rules,'two_stage':two_stage_fold(first,late,d*24.,half_life)} for d in DAYS})
        grouped[line]=forecasts
    return dict(training_sha256=PRIOR,lines=grouped)


def score(raw,frozen):
    pathways={}
    with gzip.open(checked(raw,'Homo_sapiens.gene_info.gz',TARGET_HASH),'rt') as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            if row['#tax_id']=='9606' and row['Symbol'] in frozen['lines']['MCF7']:
                if row['Symbol'] in pathways:
                    raise ValueError('Nonunique gene symbol')
                pathways[row['Symbol']]=row['GeneID']
    # Read only the receiving GEO metadata for this accession; use its own accessions as matrix keys.
    with gzip.open(checked(raw,'GSE148265_family.soft.gz',TARGET_HASH),'rt') as stream:
        samples={}
        for block in stream.read().split('^SAMPLE = ')[1:]:
            accession=block.splitlines()[0]
            labels=[s.split(' = ',1)[1] for s in block.splitlines() if s.startswith('!Sample_title = ')]
            if len(labels)!=1 or labels[0] in samples:
                raise ValueError('Ambiguous receiving condition')
            samples[labels[0]]=accession
    with gzip.open(checked(raw,'GSE148265_raw_counts_GRCh38.p13_NCBI.tsv.gz',TARGET_HASH),'rt') as stream:
        table=csv.reader(stream,delimiter='\t')
        header=next(table)
        features,counts=zip(*((r[0],list(map(int,r[1:]))) for r in table))
        counts=np.asarray(counts)
    panels={}
    for line,genes in frozen['lines'].items():
        panels[line]={}
        for day in DAYS:
            cols=[header[1:].index(samples[line+'_'+suffix]) for suffix in ('log phase_untreated',f'Day_{day}')]
            panels[line][str(day)]={}
            for norm in ('median_ratio','CPM'):
                measured,factors=cohort_contrast(features,counts[:,cols],1,norm)
                rows={g:{'observed':measured[gid],'forecast':genes[g]['by_day'][str(day)]}
                      for g,gid in pathways.items() if gid in measured}
                flat={g:v for g,v in rows.items() if genes[g]['flat_parent']}
                panels[line][str(day)][norm]=dict(n=len(rows),n_flat=len(flat),scores=summary(rows),
                    flat_scores=summary(flat),excluded=sorted(set(genes)-set(rows)),genes=rows,factors=factors)
    return dict(gene_ids=pathways,panels=panels,sources=TARGET_HASH)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','score'))
    for key in ('raw','reference_or_freeze','out'):
        cli.add_argument(key,type=Path)
    a=cli.parse_args()
    if a.stage=='freeze':
        result=freeze(a.raw,a.reference_or_freeze)
    else:
        result=score(a.raw,load(a.reference_or_freeze))
        result['frozen_sha256']=digest(a.reference_or_freeze)
    save(a.out,result)
