"""Offline assay reader for historical human MCF10A EGF response curves.

The design step reads annotations and identity fields. Only design.json belongs
on the predictor side. The extract step produces observations for scoring.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np


SOURCES = {
    'hgnc': ('hgnc/hgnc_complete_set.txt', '6df77ac3cbaeb86a6dce5e17d851ebb27b6b3cdcd2471a211a3d8464f00c54c4'),
    'symbols': ('matched/GSE69822/GSE69822_RNA-Seq_RPKMs.txt.gz',
                '407289938ea7b8ab98abc5484a72f817b21aa2f78155f49a5d5090f200eba65f'),
    'counts': ('matched/GSE69822/GSE69822_RNA-Seq_Raw_Counts.txt.gz',
               '0172f28b55d4a8ed28f02fbe6814e127b3dd87c2c1779ebebf831593b6c2eac7'),
    'clusters': ('early-rna-challenges/GPL6244.annot.gz',
                 '99ee70f87e02c75ff1c8dc57b6c40c0482c7ef2760e004301315ac34344ac6dc'),
    'exons': ('transfer/ncbi/platforms/GPL5nnn/GPL5188/soft/GPL5188_family.soft.gz.bytes0-104857599',
              '11d863abde729a05ed2438bebf946466e9da7d08efd3ef8faec5ad9c6d119bc2'),
    'GSE33538': ('early-rna-challenges/GSE33538_series_matrix.txt.gz',
                 'f51561a9888efbb147a95f263a79cb90b043fb97e65fb07bd784d1dabbbc6695'),
    'GSE53405': ('transfer/ncbi/series/GSE53nnn/GSE53405/matrix/GSE53405_series_matrix.txt.gz',
                 'ed2c398776b737e118457ae20cead57655f00dd3ef7393c27eee4f80ee396a85'),
}
WT = ('wt_2_0 wt_3b_0 wt_4_0 wt_2_15 wt_3_15 wt_4_15 '
      'wt_2_40 wt_3b_40 wt_4b_40 wt_2_90 wt_3_90 wt_4_90 '
      'wt_2_180 wt_3_180 wt_4_180 wt_2_300 wt_3_300 wt_4_300').split()
ENSEMBL = r'(ENSG[0-9]{11})(?:\.[0-9]+)?'
STUDIES = {
    'GSE69822': dict(lab='Kiselev', platform='GPL16791', arm='Parental WT, DMSO, EGF',
                     egf_ng_ml=10, withdrawal='18 h', minutes=[15,40,90,180,300], replicates=[3]*6,
                     samples=[f'GSM{i}' for i in range(1709515,1709533)], scale='counts'),
    'GSE33538': dict(lab='Weizmann', platform='GPL6244', arm='Nontargeting si-control, EGF',
                     egf_ng_ml=None, withdrawal='Unknown', minutes=[30,60,120], replicates=[2]*4,
                     samples=[f'GSM{i}' for i in range(829512,829520)], scale='log2',
                     titles=[f'si-control at T{t}, biological rep{r}' for t in (0,30,60,120) for r in (1,2)]),
    'GSE53405': dict(lab='Weizmann', platform='GPL5188', arm='EGF alone',
                     egf_ng_ml=10, withdrawal='Overnight', minutes=[20,40,60,120,240], replicates=[2,2,2,2,1,1],
                     samples=[f'GSM{i}' for i in range(1290926,1290936)], scale='linear',
                     titles=[('untreated MCF10A cells' if not t else f'{t}min EGF treated MCF10A cells')
                             +f' rep {r}' for t in (0,20,40,60,120,240) for r in ((1,2) if t<=60 else (1,))]),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source(root, key):
    filename, digest = SOURCES[key]
    path = root / filename
    require(sha(path)==digest, 'Source changed: '+filename)
    return path


def identities(rows):
    by_name, by_entrez, by_ensembl = (defaultdict(set) for _ in range(3))
    current = set()
    for row in rows:
        if row['status'] != 'Approved':
            continue
        gene = row['symbol']
        current.add(gene)
        for previous in row['prev_symbol'].split('|'):
            by_name[previous].add(gene)
        by_entrez[row['entrez_id']].add(gene)
        by_ensembl[row['ensembl_gene_id']].add(gene)

    def unique(mapping):
        return {key: next(iter(names)) for key,names in mapping.items() if key and len(names)==1}

    return unique(by_name) | {g:g for g in current}, unique(by_entrez), unique(by_ensembl)


def author_map(lines, ensembl, symbols):
    # The first two fields suffice. No condition, RPKM or response is parsed.
    names, owners = defaultdict(set), defaultdict(set)
    for line in lines:
        raw_id, raw_name, _ = line.split(None, 2)
        key = raw_id.decode().split('.')[0]
        name = raw_name.decode()
        names[key].add(name)
        owners[name].add(key)
    return {key:ensembl[key] for key,labels in names.items() if key in ensembl
            and all(symbols.get(v)==ensembl[key] and owners[v]=={key} for v in labels)}


def exon_symbol(annotation, names):
    terms = [v.split(b' // ') for v in annotation.split(b' /// ')]
    if not all(len(v)>=2 for v in terms):
        return None
    symbols = {v[1].strip().decode() for v in terms}
    return names.get(symbols.pop()) if len(symbols)==1 else None


def cluster_symbol(entrez_id, labels, names, entrez):
    gene = entrez.get(entrez_id.strip())
    if gene and all(names.get(v.strip())==gene for v in labels.split('///')):
        return gene
    return None


def annotate(path, names, entrez, exon):
    assigned = {}
    with gzip.open(path,'rb') as stream:
        for line in stream:
            if line.strip()==b'!platform_table_begin':
                break
        columns = next(stream).strip().split(b'\t')
        fields = ['ID','gene_assignment','level','probeset_type'] if exon else ['ID','Gene ID','Gene symbol']
        indices = [columns.index(k.encode()) for k in fields]
        for line in stream:
            if line.strip()==b'!platform_table_end':
                return assigned
            row = line.rstrip(b'\r\n').split(b'\t')
            probe = row[indices[0]].decode()
            if exon:
                if row[indices[2]]!=b'core' or row[indices[3]]!=b'main':
                    continue
                gene = exon_symbol(row[indices[1]], names)
            else:
                if not probe.isdecimal():
                    continue
                gene = cluster_symbol(row[indices[1]].decode(),row[indices[2]].decode(),names,entrez)
            if gene:
                require(probe not in assigned, 'Duplicate probe '+probe)
                assigned[probe]=gene
    raise ValueError('Missing platform boundary')


def registration(root):
    with source(root,'hgnc').open() as stream:
        names, entrez, ensembl = identities(csv.DictReader(stream,delimiter='\t'))
    with gzip.open(source(root,'symbols'),'rb') as stream:
        require(next(stream).split()==b'id hgnc_symbol Condition time RPKM SD'.split(),'Author header')
        genes = author_map(stream,ensembl,names)
    with gzip.open(source(root,'counts'),'rb') as stream:
        require(next(stream).startswith(b'Gene_ID,'),'Count header')
        keys = {line.partition(b',')[0].decode().split('.')[0] for line in stream}
    return {'GSE69822':{k:g for k,g in genes.items() if k in keys},
            'GSE33538':annotate(source(root,'clusters'),names,entrez,False),
            'GSE53405':annotate(source(root,'exons'),names,entrez,True)}


def public_design(maps):
    fields = ('minutes','lab','egf_ng_ml','withdrawal','replicates','platform','arm')
    return {key:dict(series=key,cell='MCF10A',baseline='own 0 min',genes=sorted(set(mapping.values())),
                     **{field:STUDIES[key][field] for field in fields})
            for key,mapping in maps.items()}


def save_json(path, obj):
    with path.open('x') as out:
        json.dump(obj,out,sort_keys=True,allow_nan=False,indent=2)
        out.write('\n')


def design(root, out):
    maps = registration(root)
    public = public_design(maps)
    require(min(len(row['genes']) for row in public.values())>5000,'Insufficient identity coverage')
    out.mkdir(exist_ok=True)
    save_json(out/'design.json', public)
    with (out/'mapping.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(maps,sort_keys=True).encode(),mtime=0))
    save_json(out/'registration.json',dict(sources=SOURCES, assays=STUDIES, wt=WT,
              mapping_sha256=sha(out/'mapping.json.gz'), design_sha256=sha(out/'design.json'),
              python=sys.version, numpy=np.__version__))
    print({k:len(v['genes']) for k,v in public.items()})


def count_rows(header, rows, columns, pattern=ENSEMBL):
    require(header[0]=='Gene_ID' and len(set(header))==len(header),'Ambiguous gene count schema')
    require(set(v for v in header if v.startswith('wt_'))==set(columns),'Unexpected WT libraries')
    positions = [header.index(c) for c in columns]
    keys, values = [], []
    for row in rows:
        require(len(row)==len(header),'Count row width')
        gene = re.fullmatch(pattern,row[0])
        if gene is None:
            continue
        selected = [row[i] for i in positions]
        require(all(v.isascii() and v.isdecimal() for v in selected),'Invalid raw WT count')
        keys.append(gene.group(1))
        values.append([int(v) for v in selected])
    require(len(set(keys))==len(keys),'Duplicate stable ID')
    return keys,np.asarray(values,dtype=np.float64)


def median_ratios(counts):
    require(np.isfinite(counts).all() and (counts>=0).all(),'Counts must be finite and nonnegative')
    positive = counts[(counts>0).all(axis=1)]
    require(len(positive)>0,'No reference genes')
    logs = np.log(positive)
    return np.exp(np.median(logs-logs.mean(axis=1,keepdims=True),axis=0))


def response(values, replicates, log_scale):
    require(values.ndim==2 and values.shape[1]==sum(replicates) and min(replicates)>0,'Group sizes')
    require(np.isfinite(values).all(),'Invalid measurements')
    means = np.add.reduceat(values, np.cumsum([0]+replicates[:-1]), axis=1)/replicates
    if log_scale:
        return means[:,1:]-means[:,0:1]
    # Undefined observations stay entirely on the scoring side.
    levels = np.full(means.shape,np.nan)
    np.log2(means,out=levels,where=means>0)
    return levels[:,1:]-levels[:,0:1]


def array_curves(stream, spec, mapping):
    metadata = {}
    for line in stream:
        if line.strip()==b'!series_matrix_table_begin':
            break
        if line.startswith((b'!Sample_title\t',b'!Sample_geo_accession\t',b'!Sample_platform_id\t')):
            key,*fields = next(csv.reader([line.decode()],delimiter='\t'))
            require(key not in metadata,'Duplicate metadata')
            metadata[key]=fields
    header = next(csv.reader([next(stream).decode()],delimiter='\t'))
    accessions = metadata['!Sample_geo_accession']
    require(header==['ID_REF',*accessions] and len(set(accessions))==len(accessions),'Array header mismatch')
    require(set(metadata['!Sample_platform_id'])=={spec['platform']},'Wrong platform')
    indices = [accessions.index(s) for s in spec['samples']]
    require([metadata['!Sample_title'][i] for i in indices]==spec['titles'],'Wrong array arm')
    # Parse only requested probe rows and the control-transfected or EGF-only arms.
    signals, groups, seen = [], defaultdict(list), set()
    for line in stream:
        if line.strip()==b'!series_matrix_table_end':
            break
        key = line.partition(b'\t')[0].strip(b'"').decode()
        if key not in mapping:
            continue
        row = line.rstrip(b'\r\n').split(b'\t')
        require(key not in seen and len(row)==len(header),'Duplicate or malformed array probe')
        seen.add(key)
        groups[mapping[key]].append(len(signals))
        signals.append([float(row[i+1]) for i in indices])
    else:
        raise ValueError('Truncated array')
    curves = response(np.asarray(signals),spec['replicates'],spec['scale']=='log2')
    collapsed = {}
    for gene, indices in groups.items():
        subset = curves[indices]
        if len(indices)==1:
            collapsed[gene] = subset[0]
        elif np.isfinite(subset).all():
            collapsed[gene] = np.median(subset, axis=0)
        else:
            collapsed[gene] = [np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan
                               for v in subset.T]
    return collapsed


def ordered_curves(genes, by_gene, times):
    require(set(by_gene)<=set(genes),'Unregistered gene')
    values = np.asarray([by_gene.get(g,[np.nan]*times) for g in genes],dtype=np.float64)
    require(values.shape==(len(genes),times) and not np.isinf(values).any(),'Unexpected curve matrix')
    return values


def extract(root, out):
    registration_record = json.loads((out/'registration.json').read_text())
    require(registration_record['design_sha256']==sha(out/'design.json'),'Changed design')
    require(registration_record['mapping_sha256']==sha(out/'mapping.json.gz'),'Changed mapping')
    require(registration_record['assays']==STUDIES and registration_record['wt']==WT,'Changed arms')
    with gzip.open(out/'mapping.json.gz','rt') as f:
        maps = json.load(f)
    design_record = json.loads((out/'design.json').read_text())
    require(public_design(maps)==design_record,'Different gene roster')
    dest = out/'score_only'
    dest.mkdir()
    stats = {}
    for key,spec in STUDIES.items():
        report = {}
        if key=='GSE69822':
            with gzip.open(source(root,'counts'),'rt') as f:
                rows = csv.reader(f,strict=True)
                ids, counts = count_rows(next(rows),rows,WT)
            factors = median_ratios(counts)
            curves = response(counts/factors,spec['replicates'],False)
            assigned = [(maps[key][ident],v) for ident,v in zip(ids,curves,strict=True) if ident in maps[key]]
            by_gene = dict(assigned)
            require(len(assigned)==len(by_gene)==len(maps[key]),'Ambiguous count identity')
            report.update(factors=factors.tolist(), normalization_genes=int((counts>0).all(axis=1).sum()),
                          total_gene_rows=len(counts))
        else:
            with gzip.open(source(root,key),'rb') as f:
                by_gene = array_curves(f,spec,maps[key])
        genes = design_record[key]['genes']
        minutes = np.array(spec['minutes'],dtype=np.int64)
        values = ordered_curves(genes,by_gene,len(minutes))
        valid = np.isfinite(values)
        target = dest/(key+'.npz')
        with target.open('xb') as f:
            np.savez_compressed(f,genes=np.array(genes),minutes=minutes,log2fc=values,valid=valid)
        report.update(mapped=len(genes),rows_found=len(by_gene),complete=int(valid.all(axis=1).sum()),
                      finite_by_time=valid.sum(axis=0).tolist(),n=int(valid.sum()),sha256=sha(target))
        stats[key] = report
        print(key,report['mapped'],report['complete'],report['n'],flush=True)
    save_json(dest/'summary.json',stats)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['design','extract'])
    parser.add_argument('root',type=Path,help='Historical assay-sources root')
    parser.add_argument('out',type=Path,help='New observation archive')
    args = parser.parse_args()
    {'design':design,'extract':extract}[args.stage](args.root,args.out)
