"""Qualify early HEK293T isotope fractions and identify physical Munich acquisitions reused in development."""
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
from repeat_turnover_accession_audit import curated_index,cross_reference,resolve
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def early_evidence(cells):
    try:unique,nratio,ratio,light,heavy=map(float,cells)
    except ValueError:return np.nan
    if not np.isfinite([unique,nratio,ratio,light,heavy]).all() or min(unique,nratio)<2 or min(ratio,light,heavy)<=0:
        return np.nan
    return 1./(1.+ratio)


def inventory(raw):
    out={}
    for left,right in combinations(raw,2):
        a,b=raw[left],raw[right]
        names=lambda rows:{r['fileName'].lower() for r in rows}
        sha=lambda rows:{r['checksum']:r['fileName'] for r in rows}
        x,y=sha(a),sha(b);shared=sorted(x.keys()&y.keys())
        out[left+'/'+right]=dict(left_raw=len(a),right_raw=len(b),common_names=len(names(a)&names(b)),common_content=len(shared),
             exact_pairs=[dict(checksum=h,left=x[h],right=y[h]) for h in shared])
    return out


def qualify(studies):
    root=studies/'2026-12-07-repeat-turnover-prospects/historic_source_qualification'
    stage=root/'boston_early';stage.mkdir(exist_ok=True)
    physical={}
    for accession in ('PXD005857','PXD008579','PXD023218'):
        pattern=accession+('_files_*' if accession=='PXD005857' else '_native_*')+'.json'
        entries=[r for p in sorted(root.glob(pattern)) for r in json.loads(p.read_text())]
        physical[accession]=[r for r in entries if r['fileName'].lower().endswith('.raw')]
        if len(physical[accession])!={'PXD005857':203,'PXD008579':192,'PXD023218':471}[accession]:raise ValueError('Incomplete native run inventory')
        if accession=='PXD005857':catalog={r['fileName']:r for r in entries}
    save_json(stage/'acquisition_overlap.json',inventory(physical))
    input_path=root/'PXD005857_proteingroups.txt';metadata=json.loads((root/'PXD005857_header.json').read_text())
    if digest(input_path)!=metadata['sha256']:raise ValueError('Different author matrix')
    config=root/'PXD005857_mqpar.xml'
    if hashlib.sha1(config.read_bytes()).hexdigest()!=catalog['mqpar.xml']['checksum']:raise ValueError('Source fitting configuration changed')
    if ET.parse(config).findtext('.//matchBetweenRuns','').lower()!='false':raise ValueError('Unexpected label transfer across measurement times')
    # Decode only ID/quality fields and the two forward six-hour control conditions.
    rows=[];skips=Counter();series=['T6-DMSO1','T6-DMSO2'];all_acc=set()
    with input_path.open('rb') as f:
        header=f.readline().decode().rstrip().split('\t');col={v:i for i,v in enumerate(header)}
        if header!=metadata['header']:raise ValueError('Different MaxQuant schema')
        flags=[col[k] for k in ('Only identified by site','Reverse','Potential contaminant')]
        columns=[[col[key+' '+sample] for key in ('Unique peptides','Ratio H/L count','Ratio H/L','Intensity L','Intensity H')] for sample in series]
        for j,line in enumerate(f):
            v=line.rstrip(b'\r\n').split(b'\t')
            if any(v[k] for k in flags):skips['decoy_contaminant_or_site_only']+=1;continue
            fractions=np.array([early_evidence([v[i] for i in band]) for band in columns])
            if not np.isfinite(fractions).any():skips['insufficient_six_hour_evidence']+=1;continue
            acc=v[col['Majority protein IDs']].decode();sym=v[col['Gene names']].decode()
            evidence=np.array([[float(v[k]) if v[k] else np.nan for k in band] for band in columns])
            all_acc.update(re.sub(r'-\d+$','',k) for k in acc.upper().split(';'))
            rows.append((j,acc,sym,fractions,evidence))
    audit=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/protein_accession_audit'
    src=audit/'human_reviewed.dat.gz';ext=audit/'human_unreviewed_loci.tsv.gz'
    if digest(src)!=json.loads((audit/'report.json').read_text())['archive_sha256']:raise ValueError('Curated UniProt reference changed')
    if digest(ext)!=json.loads((audit/'stable_identifier_extension/report.json').read_text())['unreviewed_archive_sha256']:raise ValueError('Unreviewed reference changed')
    with gzip.open(src,'rt') as f:index=curated_index(f)
    genes=set().union(*index[2].values())
    with gzip.open(ext,'rt') as f:
        for record in csv.reader(f,delimiter='\t'):
            if record[0] in all_acc:
                loci,_=cross_reference(record,index[4],index[1])
                index[0][record[0]].update(loci)
    annotations=[];accepted=[]
    for j,acc,symbols,early,support in rows:
        gene,complete,isoform,reason=resolve(acc,symbols,index,genes)
        annotations.append(dict(row=j,majority=acc,source_symbol=symbols,gene=gene,all_accessions_resolved=complete,
                                explicit_isoforms_supported=isoform,reason=reason))
        if not (gene and complete and isoform):skips['ambiguous_or_incomplete_current_locus']+=1;continue
        accepted.append((j,gene,early,support))
    bins=defaultdict(list)
    for _,gene,old,_ in accepted:bins[gene].append(old)
    ordered=sorted(bins);matrix=[]
    for g in ordered:
        values=np.asarray(bins[g])
        matrix.append([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan for v in values.T])
    matrix=np.asarray(matrix)
    packet=stage/'six_hour.npz'
    save_npz(packet,dict(genes=np.array(ordered),old_fraction=matrix,groups=np.array([a[0] for a in accepted]),
        group_gene=np.array([a[1] for a in accepted]),group_old=np.array([a[2] for a in accepted]),
        group_six_hour_evidence=np.array([a[3] for a in accepted]),physical_samples=np.array(series)))
    save_json(stage/'annotations.json',annotations)
    save_json(stage/'source.json',dict(matrix=digest(input_path),source_sha1=metadata['sha1'],configuration=digest(config),
        reviewed=digest(src),unreviewed=digest(ext),packet=digest(packet),annotations=digest(stage/'annotations.json'),
        overlap=digest(stage/'acquisition_overlap.json'),genes=len(ordered),groups=len(accepted),both=int(np.isfinite(matrix).all(1).sum()),
        per_replicate=np.isfinite(matrix).sum(0).tolist(),median_by_replicate=np.nanmedian(matrix,0).tolist(),skips=dict(skips),
        time_six_source_groups=len(rows),target_16h_values_decoded=0,chemical_label='heavy arginine and lysine represent newly made protein in both forward runs',
        identification_scope='Joint MaxQuant protein identification across the experiment; per-run unique peptides, ratio counts and both isotope intensities required.',
        code=digest(Path(__file__))))


if __name__=='__main__':qualify(Path(sys.argv[1]).resolve())
