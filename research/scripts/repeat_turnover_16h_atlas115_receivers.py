"""Decode the two registered 16-hour sites only after checking the signed forecast archive."""
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from repeat_p21_probability109_issue import checked
from repeat_turnover_accession_audit import curated_index, cross_reference
from repeat_turnover_boston_early import early_evidence
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def source_index(studies, eligible):
    area=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/protein_accession_audit'
    src=checked(area/'human_reviewed.dat.gz',json.loads((area/'report.json').read_text())['archive_sha256'])
    ext=checked(area/'human_unreviewed_loci.tsv.gz',json.loads((area/'stable_identifier_extension/report.json').read_text())['unreviewed_archive_sha256'])
    with gzip.open(src,'rt') as f:accessions,symbols,_,isoforms,stable=curated_index(f)
    # A conflict with an unrelated gene disqualifies an accession even when the
    # other candidate is absent from the enrollment panel.
    with gzip.open(ext,'rt') as f:
        for record in csv.reader(f,delimiter='\t'):
            loci,_=cross_reference(record,stable,symbols)
            if eligible.intersection(loci):accessions[record[0]].update(loci)
    mapped={k:next(iter(v)) for k,v in accessions.items() if len(v)==1 and eligible.intersection(v)}
    mapped.update({iso:mapped[iso.rsplit('-',1)[0]] for iso in isoforms if iso.rsplit('-',1)[0] in mapped})
    return mapped,{k:sorted(v) for k,v in symbols.items()},dict(reviewed=digest(src),unreviewed=digest(ext))


def verify_issue(studies,backup):
    sys.path.insert(0,str(backup))
    from create_recovery import signer_fingerprint,verify_signed_receipt
    root=studies/'2026-12-08-repeat-protein-16h-transfer'
    proof=json.loads((root/'issue_restore.json').read_text());archive=Path(proof['snapshot'])
    verify_signed_receipt(archive,signer_fingerprint(backup/'signing/recovery_ed25519.pub'))
    inventory=checked(archive/'data/release.sha256',proof['release'])
    signed={s[66:]:s[:64] for s in inventory.read_text().splitlines()}
    required=['primary.npz','conventional.npz','registration.md','colorado_receiving_registry.json','gene_identifiers.json']
    for item in required:
        h=signed['study/'+item];checked(root/item,h);checked(archive/'data/study'/item,h)
    with np.load(root/'primary.npz') as b:
        if len(set(b['ids']))!=1024 or len(set(b['names']))!=44 or b['values'].shape!=(1024,44):raise ValueError('Incomplete primary comparator field')
    return root,proof


def measure_groups(ids,header,rows,acc_map,symbols):
    col={k:i for i,k in enumerate(header)}
    flags=[col[k] for k in ('Only identified by site','Reverse','Potential contaminant')]
    columns=[[col[key+' '+sample] for key in ('Unique peptides','Ratio H/L count','Ratio H/L','Intensity L','Intensity H')]
             for sample in ('T16_DMSO1','T16_DMSO2')]
    ordered={g:i for i,g in enumerate(ids)};groups=defaultdict(list)
    for line in rows:
        v=line.rstrip(b'\r\n').split(b'\t')
        if any(v[k] for k in flags):continue
        majority=v[col['Majority protein IDs']].decode().upper().split(';')
        matches={acc_map.get(k) for k in majority}
        if len(matches)!=1:continue
        gene=next(iter(matches))
        if gene not in ordered:continue
        declared=v[col['Gene names']].decode().upper().split(';')
        if any(s in symbols and gene not in symbols[s] for s in declared):continue
        for j,band in enumerate(columns):
            value=early_evidence([v[i] for i in band])
            if np.isfinite(value):groups[(ordered[gene],j)].append(value)
    out=np.full((len(ids),2),np.nan);counts=np.zeros((len(ids),2),dtype=int)
    for key,vals in groups.items():out[key]=np.median(vals);counts[key]=len(vals)
    return out,counts


def pool_backbones(ids,runs):
    # A sequence measured in multiple physical fractions is still one backbone.
    by_pair=defaultdict(list)
    for genes,sequences,fractions in runs:
        for g,seq,frac in zip(genes,sequences,fractions,strict=True):by_pair[g,seq].append(frac)
    by_gene=defaultdict(list)
    for (g,seq),values in by_pair.items():by_gene[g].append(np.median(values))
    counts=np.array([len(by_gene[g]) for g in ids]);values=np.full(len(ids),np.nan)
    for i in np.flatnonzero(counts>=2):values[i]=np.median(by_gene[ids[i]])
    return values,counts


def prepare(studies):
    root=studies/'2026-12-08-repeat-protein-16h-transfer'
    with np.load(root/'conventional.npz') as b: ids=b['ids']
    accessions,symbols,source=source_index(studies,set(ids))
    out=root/'gene_identifiers.json';save_json(out,dict(accessions=accessions,symbols=symbols,sources=source))
    return out


def boston(studies,backup):
    root,proof=verify_issue(studies,backup)
    base=studies/'2026-12-07-repeat-turnover-prospects/historic_source_qualification'
    ident=json.loads((root/'gene_identifiers.json').read_text());metadata=json.loads((base/'PXD005857_header.json').read_text())
    source=checked(base/'PXD005857_proteingroups.txt',metadata['sha256'])
    with np.load(root/'conventional.npz') as b:ids=b['ids']
    with source.open('rb') as f:
        header=f.readline().decode().rstrip().split('\t')
        if header!=metadata['header']:raise ValueError('Different source schema')
        target,support=measure_groups(ids,header,f,ident['accessions'],ident['symbols'])
    dest=root/'outcomes/boston.npz'
    save_npz(dest,dict(ids=ids,old_fraction=target,support=support,cultures=np.array(['T16_DMSO1','T16_DMSO2'])))
    save_json(dest.with_suffix('.json'),dict(source=digest(source),issue_release=proof['release'],outcome=digest(dest),
        ident=digest(root/'gene_identifiers.json'),eligible=len(ids),measured=np.isfinite(target).sum(0).tolist()))


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(Path(sys.argv[2]).resolve())
    else:boston(Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve())
