"""Use independent late MYC RNA to localize the EGF/PBS total-protein error."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import statistics

import score_dusp6_gse152409 as gross
import score_dusp6_gse282654 as independent
from score_dusp6_hgf import SAMPLES as HGF_SAMPLES

ROOT=Path(__file__).resolve().parents[1]
MYC='ENSG00000136997.15'
REFS={'ENST00000259523.10':'MYC-002','ENST00000517291.1':'MYC-003','ENST00000613283.1':'MYC-201',
      'ENST00000621592.5':'MYC-001','ENST00000377970.6':'MYC-006','ENST00000524013.1':'MYC-004','ENST00000520751.1':'MYC-005'}
EGF48={
4614884:('02_RNA_EGF_48_S8_L005',6384594,'4f3667f1d256ba9e02efd4d050d1288a3b3e57ebfb92b77a88af1c166f40e7bd'),
4614885:('03_RNA_EGF_48_5nM_S9_L003',6362483,'a9483e80589ff3105729d5d58911f6ee7117378738030ba82adba089bac56d16'),
4614886:('04_RNA_EGF_48_5nM_S21_L006',6396846,'240e7a97a4112086ebb17b43516d37acfc5954d2ba19af088d41c2822e6253ff'),
4614887:('01_RNA_EGF_48_5nM_S15_L004',6360246,'96e9ab9f11ba516941ff74394be4560cd01b9cd6aff7417bb5ce870b938b2029')}
SAMPLES={**gross.SAMPLES, **{k:v for k,v in HGF_SAMPLES.items() if '_PBS_48_' in v[0]}, **EGF48}
BALANCE=ROOT/'results/myc_late_balance_forecast.json'


def digest(body):
    return sha256(body).hexdigest()


def cohort_fold(pbs,egf):
    if not pbs or not egf or min(pbs+egf)<0 or not all(math.isfinite(x) for x in pbs+egf):
        raise ValueError('Invalid RNA cohort')
    base, stimulated = statistics.mean(pbs), statistics.mean(egf)
    if min(base,stimulated)<=0:
        raise ValueError('Cannot evaluate a zero cohort')
    return stimulated/base


def conditional(factors, rna_fold):
    return factors['protein_fold']/factors['RNA_fold']*rna_fold


def extract_tpm(body, refs):
    members = {}
    with gzip.GzipFile(fileobj=io.BytesIO(body)) as f:
        if f.readline().split()!=[b'target_id',b'length',b'eff_length',b'est_counts',b'tpm']:
            raise ValueError('Invalid Kallisto header')
        # Scan complete transcript IDs while keeping only the seven MYC quantities.
        for line in f:
            fields=line.rstrip(b'\r\n').split(b'\t')
            tags=fields[0].decode().split('|')
            if tags[0] not in refs and (len(tags)<2 or tags[1].split('.')[0]!=MYC.split('.')[0]):
                continue
            if (len(fields)!=5 or len(tags)<6 or tags[1]!=MYC or tags[0] in members or
                    tags[0] not in refs or tags[4]!=refs[tags[0]] or tags[5]!='MYC'):
                raise ValueError('Unexpected MYC transcript or duplicate')
            value=float(fields[4])
            if not math.isfinite(value) or value<0:
                raise ValueError('Invalid TPM')
            members[tags[0]]=value
    if set(members)!=set(refs):
        raise ValueError('Incomplete MYC transcripts')
    return members


def independent_forecast():
    parent=(ROOT/'results/gse282654_dusp6_score.json').read_bytes()
    if digest(parent)!='65d9a33fcc625f68c3842d01245b31cf90e0f20fdac1b10934c8a5a4d2cc8a1f':
        raise ValueError('Prior six-library normalization mismatch')
    reference=json.loads(parent)
    counts=gross.get(independent.COUNTS_URL,independent.MAX_COMPRESSED)
    if digest(counts)!=reference['input_compressed_sha256']:
        raise ValueError('Independent count matrix identity')
    reader=csv.DictReader(io.StringIO(gzip.decompress(counts).decode()))
    if reader.fieldnames!=independent.HEADER:
        raise ValueError('Count matrix header')
    hits=[row for row in reader if row['ensembl_gene_id'].split('.')[0]==MYC.split('.')[0] or row['hgnc_symbol']=='MYC']
    if len(hits)!=1 or hits[0]['ensembl_gene_id'].split('.')[0]!=MYC.split('.')[0] or hits[0]['hgnc_symbol']!='MYC':
        raise ValueError('Independent MYC identity')
    samples=independent.SAMPLES
    values=[float(hits[0][s['column']])/reference['size_factors'][s['column']] for s in samples]
    fold=cohort_fold(values[:3],values[3:])
    omissions=[cohort_fold([x for i,x in enumerate(values[:3]) if i!=p],
                           [x for i,x in enumerate(values[3:]) if i!=e]) for p in range(3) for e in range(3)]
    model_body=BALANCE.read_bytes()
    model=json.loads(model_body)
    return dict(independent_RNA={'series':independent.SERIES, 'hour':24, 'fold':fold,
                    'source_sha256':digest(counts),'size_factor_reference_sha256':digest(parent),
                    'normalized_libraries':{s['GSM']:v for s,v in zip(samples,values)},'group_order':['PBS','EGF'],
                    'leave_one_per_group_folds':omissions},
                current_balance_sha256=digest(model_body),hours=[24,48],
                conditional_RNA=[fold,fold],conditional_protein=[conditional(row,fold) for row in model['matched'][-2:]])


def library(gsm):
    suffix,size,metadata_sha=SAMPLES[gsm]
    url=f'https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4614nnn/GSM{gsm}/suppl/GSM{gsm}_RNA171220LH_{suffix}_abundance.tsv.gz'
    group='EGF' if '_EGF_' in suffix else 'PBS'
    hour=int(suffix.split('_')[3])
    metadata=gross.get(f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM{gsm}&targ=self&form=text&view=brief',16384)
    required=('!Sample_series_id = GSE152409', '!Sample_platform_id = GPL16791',
              f'!Sample_characteristics_ch1 = treatment: {group}',f'!Sample_characteristics_ch1 = timepoint: {hour} h',
              '!Sample_characteristics_ch1 = treatment concentration: '+('10' if group=='EGF' else '0')+' ng/ml',
              url.replace('https:','ftp:'))
    if digest(metadata)!=metadata_sha or not all(k in metadata.decode() for k in required):
        raise ValueError(f'Gross sample identity {gsm}')
    body=gross.get(url,size)
    if len(body)!=size:
        raise ValueError('Gross library byte count')
    transcripts=extract_tpm(body,REFS)
    return gsm,dict(hour=hour,group=group,ambiguous_label='5nM' in suffix,transcript_TPM=transcripts,
                    total_TPM=sum(transcripts.values()),url=url,sha256=digest(body),metadata_sha256=metadata_sha)


def evaluate(path, forecast_sha):
    frozen=path.read_bytes()
    if digest(frozen)!=forecast_sha:
        raise ValueError('Independent conditional forecast changed')
    forecast=json.loads(frozen)
    if digest(BALANCE.read_bytes())!=forecast['current_balance_sha256']:
        raise ValueError('Selected model trajectory changed')
    annotation=gross.get(gross.GENES_URL,4443938)
    if digest(annotation)!=gross.GENES_SHA:
        raise ValueError('GENCODE annotation mismatch')
    tags=[line.split('\t') for line in gzip.decompress(annotation).decode().splitlines() if '\tMYC\t' in line]
    if {t[4]:t[5] for t in tags if t[0]==MYC and t[1]=='MYC' and t[6]=='protein_coding'}!=REFS or len(tags)!=len(REFS):
        raise ValueError('GENCODE MYC transcript census')
    with ThreadPoolExecutor(max_workers=3) as executor:
        samples=dict(executor.map(library,sorted(SAMPLES)))
    measured_body=(ROOT/'results/gross_myc_protein_kinetics_score.json').read_bytes()
    if digest(measured_body)!='8ade8bfef0344b0a3a06c65fdeb21f34fd200b7dfb16afe5b915a8b383f65c55':
        raise ValueError('Gross matched protein observations changed')
    proteins=[2**v for v in json.loads(measured_body)['observed_log2_egf_over_pbs'][-2:]]
    model=json.loads(BALANCE.read_bytes())['matched'][-2:]
    groups={}
    for name,clean in [('primary',True),('all_nominal',False)]:
        rows=[]
        for i,h in enumerate(forecast['hours']):
            sets=[[n for n,s in samples.items() if s['hour']==h and s['group']==g and (not clean or not s['ambiguous_label'])]
                  for g in ['PBS','EGF']]
            def mean_ratio(field):
                return cohort_fold(*[[samples[n][field] for n in subset] for subset in sets])
            rna=mean_ratio('total_TPM')
            measured_rna_protein=conditional(model[i],rna)
            residual=proteins[i]/measured_rna_protein
            rows.append(dict(hour=h, PBS=sets[0], EGF=sets[1], RNA_fold=rna, protein_fold=proteins[i],
                 modeled_RNA_fold=model[i]['RNA_fold'],modeled_protein_fold=model[i]['protein_fold'],
                 conditional_protein_from_Gross_RNA=measured_rna_protein,unexplained_protein_per_RNA_fold=residual,
                 equivalent_treated_half_life_min_if_PBS_10=10*residual,
                 independent_RNA_log2_error=abs(math.log2(forecast['conditional_RNA'][i]/rna)),
                 selected_RNA_log2_error=abs(math.log2(model[i]['RNA_fold']/rna)),
                 independent_conditional_protein_log2_error=abs(math.log2(forecast['conditional_protein'][i]/proteins[i])),
                 selected_protein_log2_error=abs(math.log2(model[i]['protein_fold']/proteins[i]))))
        groups[name]=rows
    return dict(series='GSE152409',annotation_sha256=gross.GENES_SHA,forecasts_sha256=forecast_sha,
                protein_evidence_sha256=digest(measured_body),samples=samples,groups=groups,fit=False)


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--out',type=Path,required=True)
    arg.add_argument('--forecast',type=Path)
    arg.add_argument('--forecast-sha256')
    args=arg.parse_args()
    if bool(args.forecast)!=bool(args.forecast_sha256):
        arg.error('Supply both the conditional forecast and its recorded SHA-256')
    result=evaluate(args.forecast,args.forecast_sha256) if args.forecast else independent_forecast()
    with args.out.open('x') as stream:
        json.dump(result,stream,allow_nan=False,separators=(',',':'))
        stream.write('\n')


if __name__=='__main__':
    main()
