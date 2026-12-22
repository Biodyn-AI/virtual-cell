"""Time-matched MCF10A EGF assay extraction. No model or prediction inputs."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import re
import sys
from statistics import median

import numpy as np

from scripts.systems_egf_reference import cluster_symbol, identities, median_ratios, ordered_curves
from scripts.systems_egf_reference import require, save_json, sha, source as prior_source


GROSS = 'GSE152409'
MCLEAN = 'GSE282654'
WOLFER = 'GSE14987'
SOURCES = {
    'gencode': ('matched/GSE152409/wgEncodeGencodeAttrsV24.txt.gz',
                '1613d2e634caf7cd02fd726c0c8a2d1717e53d562963de132a8f5fbd7ed5085e'),
    'gpl570': ('early-rna-challenges/GPL570.annot.gz',
               'd7cd44352127b1e34f3a720ebea86093ef255a38f1612a85a2962b71bde8f394'),
    WOLFER: ('early-rna-challenges/GSE14987_series_matrix.txt.gz',
             'c797d97a64f56235a53d563588b1df89e08c6fb6be4d9af8b0dd1eeb60c59ff5'),
    MCLEAN: ('matched/GSE282654/GSE282654_MDD_ligandCombination_RNAseq_counts_allGene.csv.gz',
             '6a50e3f9decd4ad292058b71e17f6735d473aa13a1af731518237e751cda384b')
}
# The seven historical primary records in order PBS24, EGF24, PBS48, EGF48.
GROSS_GROUPS = ((4614844,4614845),(4614881,4614882,4614883),(4614848,),(4614884,))
GROSS_HASHES = {
    4614844: ('5815e4251580719d55880d883a3d55be4394460983115abd1b00c3faf7933298',
              'bc17403447f65c10524ee53fbadf503572aaabc2fa70b3249b0013a4023cc8d3'),
    4614845: ('a96fac89f0feb63ac44d1a03308c51ef30dd37cec11365877a7e578efdaa8e63',
              'ead52283549d074b73119f0795cd4038a5da153fd939a04a316527b07d5d9ba3'),
    4614881: ('b2edf7de8b8eac10441726072c025cc97f5c3af3064d97a3146514a74fdb95fa',
              '5b7194d49c93523843a1ea5c23695b5dd694bbeeebfb12356ec0a096c3292f4e'),
    4614882: ('2396a37c42536f5ed21d75f2edf13b6c4b1b45cb2907aa521e0d22ba1fbfdb40',
              '4730d67569b7257c67188d593ec87723481b1e64c42878400e1fc2c6a83a857f'),
    4614883: ('8f70c6499b1c474e7289b1476d4803380a0b5bc269597533f671840c1a7d8d89',
              '6e1c721a698de8c80baa3e002336651f412c4264e91a450ff3be041710dba020'),
    4614848: ('f88d263908efde6b68f3fee68fadd2c2b2d20b9ef2f3b0871372302c05c378c9',
              'f0831893f79e2a09c82043d73de872504dcb72f7b54fe1d556314c4caade51a5'),
    4614884: ('2b579760e86d8834e75f3c50bfb4da83a02d7f60910802d20604bb2642e85b04',
              '4f3667f1d256ba9e02efd4d050d1288a3b3e57ebfb92b77a88af1c166f40e7bd'),
}
MCLEAN_COLUMNS = [f'RNA200630LH_{r}_{arm}_S{9*(r-1)+offset}'
                  for arm,offset in [('PBS',2),('EGF',3)] for r in (1,2,3)]
WOLFER_ARRAYS = [f'GSM37414{k}' for k in (1,2,3,7,8,9)]
SITES = {
    GROSS: dict(lab='OHSU', arm='Gross EGF alone', baseline='matched PBS', platform='GPL16791',
                withdrawal='18 h', egf_ng_ml=10, minutes=[1440,2880], replicates=[[2,3],[1,1]]),
    MCLEAN: dict(lab='OHSU', arm='McLean EGF alone', baseline='matched PBS', platform='GPL16791',
                 withdrawal='18 h', egf_ng_ml=10, minutes=[1440], replicates=[[3,3]]),
    WOLFER: dict(lab='Wolfer', arm='empty vector, EGF', baseline='matched vector control', platform='GPL570',
                 withdrawal='Unknown', egf_ng_ml=50, minutes=[120], replicates=[[3,3]]),
}


def checked(root,key):
    name,digest=SOURCES[key]
    path=root/name
    require(sha(path)==digest,'Source changed '+name)
    return path


def author_names(root):
    with prior_source(root,'hgnc').open() as f:
        return identities(csv.DictReader(f, delimiter='\t'))


def gross_libraries(root):
    folder=root/'matched'/GROSS
    paths=[]
    for group,ids in enumerate(GROSS_GROUPS):
        arm,concentration=('EGF',10) if group%2 else ('PBS',0)
        hour=24 if group<2 else 48
        for accession in ids:
            digest,meta_digest=GROSS_HASHES[accession]
            record=folder/'metadata'/f'GSM{accession}_brief.soft'
            require(sha(record)==meta_digest,'Gross metadata')
            text=record.read_text()
            terms=['cell line: MCF10A',f'treatment: {arm}',f'treatment concentration: {concentration} ng/ml',
                   f'timepoint: {hour} h','After 18 hours of incubation in EM','GENCODE V24',
                   'Oregon Health and Science University']
            require(all(term in text for term in terms),'Incorrect Gross protocol')
            path,=folder.glob(f'GSM{accession}_*abundance.tsv.gz')
            require('5nM' not in path.name and f'_RNA_{arm}_{hour}_' in path.name
                    and path.name in text and sha(path)==digest,'Incorrect historical library')
            paths.append(path)
    return paths


def gencode(rows,names,ensembl):
    genes, compounds, rejected = {}, defaultdict(set), set()
    for row in rows:
        ident, symbol, tx=row[0], row[1], row[4]
        stable=ident.split('.')[0]
        if stable not in ensembl:
            continue
        gene=ensembl[stable]
        if names.get(symbol)!=gene or (gene in genes and genes[gene]!=ident) or tx in compounds[gene]:
            rejected.add(gene)
        genes[gene]=ident
        compounds[gene].add(tx)
    return {ident:[gene,sorted(compounds[gene])] for gene,ident in genes.items() if gene not in rejected}


def probes(rows,names,entrez):
    selected, fallback = defaultdict(list), defaultdict(list)
    for row in rows:
        probe=row['ID']
        if probe=='!platform_table_end':
            break
        gene=cluster_symbol(row['Gene ID'], row['Gene symbol'], names, entrez)
        if not gene:
            continue
        if probe.partition('_')[2]=='at':
            selected[gene].append(probe)
        elif probe.endswith('_s_at'):
            fallback[gene].append(probe)
    assigned={}
    for gene in sorted(selected.keys()|fallback.keys()):
        for probe in selected[gene] or fallback[gene]:
            require(probe not in assigned,'Duplicate probe')
            assigned[probe]=gene
    return assigned


def count_mapping(rows,names,ensembl):
    # A pseudoautosomal Y copy must not collide with its X counterpart.
    seen, mapping = set(), {}
    for ident,label in rows:
        stable=re.sub(r'\.[0-9]+(?=_PAR_Y$|$)','',ident)
        require(stable not in seen,'Duplicate stable ID')
        seen.add(stable)
        if stable in ensembl and names.get(label)==ensembl[stable]:
            mapping[ident]=ensembl[stable]
    require(len(mapping)==len(set(mapping.values())), 'Ambiguous submitted gene rows')
    return mapping


def public_design(maps):
    entries={}
    for code, mapping in maps.items():
        genes=[item[0] for item in mapping.values()] if code==GROSS else mapping.values()
        entries[code]=dict(series=code,cell='MCF10A',genes=sorted(set(genes)),**SITES[code])
    return entries


def design(root,out):
    labels,entrez,ensembl=author_names(root)
    with gzip.open(checked(root,'gencode'),'rt') as f:
        gross=gencode(csv.reader(f,delimiter='\t'),labels,ensembl)
    with gzip.open(checked(root,'gpl570'),'rt') as f:
        for line in f:
            if line.strip()=='!platform_table_begin':
                break
        wolfer=probes(csv.DictReader(f,delimiter='\t'),labels,entrez)
    with gzip.open(checked(root,MCLEAN),'rt') as f:
        reader=csv.reader(f)
        header=next(reader)
        require(header[:2]==['ensembl_gene_id','hgnc_symbol'] and set(MCLEAN_COLUMNS)<=set(header),
                'McLean schema')
        mclean=count_mapping((row[:2] for row in reader),labels,ensembl)
    paths=gross_libraries(root)
    checked(root,WOLFER)
    maps={GROSS:gross,MCLEAN:mclean,WOLFER:wolfer}
    public=public_design(maps)
    require(min(len(v['genes']) for v in public.values())>5000,'Insufficient coverage')
    out.mkdir(exist_ok=True)
    save_json(out/'design.json', public)
    with (out/'mapping.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(maps,sort_keys=True).encode(),mtime=0))
    save_json(out/'registration.json',dict(sources=SOURCES,hgnc=sha(prior_source(root,'hgnc')),
              registration_sha256=sha(out/'mapping.json.gz'), design_sha256=sha(out/'design.json'),
              gross_groups=GROSS_GROUPS,gross_hashes=GROSS_HASHES,gross_files=[p.name for p in paths],
              mclean_columns=MCLEAN_COLUMNS,wolfer_arrays=WOLFER_ARRAYS,python=sys.version,numpy=np.__version__))
    print({k:len(v['genes']) for k,v in public.items()})


def totals(rows,mapping,names):
    """Match the entire reference transcript set in this sample or leave the gene missing."""
    quantities=defaultdict(dict)
    rejected=set()
    for row in rows:
        tags=row[0].split('|')
        if len(tags)<6 or tags[1] not in mapping:
            continue
        tx,ident=tags[:2]
        gene=mapping[ident][0]
        if names.get(tags[5])!=gene or tx in quantities[ident]:
            rejected.add(ident)
            continue
        tpm=float(row[4])
        require(math.isfinite(tpm) and tpm>=0,'Invalid transcript abundance')
        quantities[ident][tx]=tpm
    return {gene:math.fsum(quantities[key].values()) for key,(gene,transcripts) in mapping.items()
            if key not in rejected and key in quantities and set(quantities[key])==set(transcripts)}


def contrasts(matrix,groups):
    """Apply each contemporaneous reference separately, in physical time order."""
    require(matrix.ndim==2 and matrix.shape[1]==sum(map(sum,groups)),'Reference group size')
    start=0
    curves=np.full((len(matrix),len(groups)),np.nan)
    for i,(control,treated) in enumerate(groups):
        split=start+control
        left=matrix[:,start:split].mean(axis=1)
        right=matrix[:,split:split+treated].mean(axis=1)
        eligible=(np.isfinite(left) & np.isfinite(right) & (left>0) & (right>0))
        curves[eligible,i]=np.log2(right[eligible])-np.log2(left[eligible])
        start=split+treated
    return curves


def gross_counts(root,mapping,report):
    names=author_names(root)[0]
    genes=sorted(v[0] for v in mapping.values())
    arrays=[]
    for path in gross_libraries(root):
        with gzip.open(path,'rt') as f:
            reader=csv.reader(f,delimiter='\t')
            require(next(reader)==['target_id','length','eff_length','est_counts','tpm'],'Kallisto schema')
            values=totals(reader,mapping,names)
        arrays.append([values.get(g,np.nan) for g in genes])
    matrix=np.asarray(arrays).T
    report['complete_transcript_sets_per_sample']=np.isfinite(matrix).sum(axis=0).tolist()
    return dict(zip(genes,contrasts(matrix,SITES[GROSS]['replicates']),strict=True))


def mclean_counts(root,mapping,report):
    with gzip.open(checked(root,MCLEAN),'rt') as f:
        reader=csv.reader(f)
        header=next(reader)
        require(len(set(header))==len(header),'Repeated McLean columns')
        selection=[header.index(c) for c in MCLEAN_COLUMNS]
        counts,ids=[],[]
        for row in reader:
            ids.append(row[0])
            counts.append([float(row[i]) for i in selection])
    matrix=np.asarray(counts)
    factors=median_ratios(matrix)
    report.update(factors=factors.tolist(),normalization_genes=int((matrix>0).all(axis=1).sum()))
    response=contrasts(matrix/factors,SITES[MCLEAN]['replicates'])
    return {mapping[k]:values for k,values in zip(ids,response,strict=True) if k in mapping}


def array_response(rows,mapping):
    curves=defaultdict(list)
    for key,values in rows.items():
        if all(math.isfinite(x) and x>0 for x in values):
            curves[mapping[key]].append(math.log2(math.fsum(values[3:])/math.fsum(values[:3])))
    return {g:[median(v)] for g,v in curves.items()}


def wolfer_counts(root,mapping,report):
    with gzip.open(checked(root,WOLFER),'rt') as f:
        reader=csv.reader(f,delimiter='\t')
        meta={}
        for row in reader:
            if row==['!series_matrix_table_begin']:
                break
            if row and row[0] in ('!Sample_title','!Sample_geo_accession','!Sample_platform_id',
                                  '!Sample_treatment_protocol_ch1','!Sample_data_processing'):
                meta[row[0]]=row[1:]
        labels=meta['!Sample_geo_accession']
        require(next(reader)==['ID_REF',*labels] and len(set(labels))==len(labels),'Array header mismatch')
        indices=[labels.index(gsm) for gsm in WOLFER_ARRAYS]
        titles=[f'{arm}, biological rep{i}' for arm in ('vector control','EGF stimulation') for i in (1,2,3)]
        for j,title in zip(indices,titles,strict=True):
            require(meta['!Sample_title'][j]==title and meta['!Sample_platform_id'][j]=='GPL570'
                    and '50 ng/ml for 2 hours' in meta['!Sample_treatment_protocol_ch1'][j]
                    and 'MAS5' in meta['!Sample_data_processing'][j],'Wolfer protocol')
        probes={}
        for row in reader:
            if row==['!series_matrix_table_end']:
                break
            if row[0] in mapping:
                require(row[0] not in probes and len(row)==1+len(labels),'Array row mismatch')
                probes[row[0]]=[float(row[i+1]) if row[i+1] not in ('','null','NA') else math.nan for i in indices]
        else:
            raise ValueError('Truncated array')
    report.update(mapped_probes=len(mapping),array_probes=len(probes))
    return array_response(probes,mapping)


def extract(root,out):
    evidence=json.loads((out/'registration.json').read_text())
    require(evidence['design_sha256']==sha(out/'design.json'),'Changed design')
    require(evidence['registration_sha256']==sha(out/'mapping.json.gz'),'Changed registration')
    with gzip.open(out/'mapping.json.gz','rt') as f:
        maps=json.load(f)
    public=public_design(maps)
    require(public==json.loads((out/'design.json').read_text()),'Mismatched sampling frame')
    dest=out/'score_only'
    dest.mkdir()
    stats={}
    for key,reader in ((GROSS,gross_counts),(MCLEAN,mclean_counts),(WOLFER,wolfer_counts)):
        report={}
        by_gene=reader(root,maps[key],report)
        genes=public[key]['genes']
        minutes=np.array(public[key]['minutes'],dtype=np.int64)
        curve=ordered_curves(genes,by_gene,len(minutes))
        valid=np.isfinite(curve)
        target=dest/(key+'.npz')
        with target.open('xb') as f:
            np.savez_compressed(f,genes=np.array(genes),minutes=minutes,log2fc=curve,valid=valid)
        report.update(mapped=len(genes),complete=int(valid.all(axis=1).sum()),n=int(valid.sum()),
                      finite_by_time=valid.sum(axis=0).tolist(),sha256=sha(target))
        stats[key]=report
        print(key,report['mapped'],report['complete'],report['n'],flush=True)
    save_json(dest/'summary.json',stats)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['design','extract'])
    parser.add_argument('root',type=Path,help='Historical assay-sources root')
    parser.add_argument('out',type=Path,help='New observation archive')
    args=parser.parse_args()
    {'design':design,'extract':extract}[args.stage](args.root,args.out)
