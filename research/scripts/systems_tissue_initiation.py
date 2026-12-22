"""Study 791. Reference leader summaries and human translation machinery."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_architecture as base
from scripts import systems_serum_roster as reference
from scripts.systems_promoters_issue import digest, guard, inventory, REPO, resources

PLAN = '67c059cd485227b022725504be322f97b0168fda8673dd4667caa9992e30571e'
PRIOR = '1e921e3f69e4e3dd9ffb27e7ba87add21f6e9d7a7341002b75b78caba486350b'
LEADER = ('starts_C','initial_CT','initial_C_then_CT','fraction_CT10','fraction_CT30')
GROUPS = ('L ribosomal proteins','S ribosomal proteins','Mitochondrial ribosomal proteins',
          'Ribosome biogenesis factors','Eukaryotic translation initiation factor 3 complex subunits')
CODE = ('scripts/systems_tissue_initiation.py','tests/test_systems_tissue_initiation.py',
        'scripts/systems_architecture.py','scripts/systems_chromatin.py','scripts/systems_serum_roster.py',
        'scripts/systems_promoters_issue.py','scripts/systems_proteostasis_issue.py')


def leader(text):
    if not text:
        return [np.nan]*len(LEADER)
    run = len(text)-len(text.lstrip('CT'))
    def share(segment):
        return (segment.count('C')+segment.count('T'))/len(segment)
    return [int(text[0]=='C'),run,run if text[0]=='C' else 0,share(text[:10]),share(text[:30])]


def leaders(meta,sequences):
    out = np.full((len(meta['valid']),len(LEADER)),np.nan)
    for i in np.flatnonzero(meta['valid']):
        name = meta['transcript'][i]
        header,seq = sequences[name]
        length,cds,start,tail = map(int,meta['features'][i,:4])
        if (header.split()[0]!=name or length!=len(seq) or length!=start+cds+3+tail
                or seq[start+cds:start+cds+3] not in base.STOPS or set(seq)-set('ACGT')):
            raise ValueError('Different transcript or sequence boundaries')
        out[i] = leader(seq[:start])
    return out


def members(genes,ids,rows):
    lookup = {}
    for row in rows:
        if row['status']=='Approved':
            key = row['hgnc_id']
            if key in lookup:
                raise ValueError('Duplicate approved identifier')
            lookup[key] = row['symbol'],set(row['gene_group'].split('|'))
    flags = np.empty((len(genes),len(GROUPS)),bool)
    for i,(gene,key) in enumerate(zip(genes,ids,strict=True)):
        if key not in lookup or gene!=lookup[key][0]:
            raise ValueError('Unresolved group catalog')
        flags[i] = [name in lookup[key][1] for name in GROUPS]
    return flags


def issue(dest):
    arch = dest.parent/'2026-12-18-systems-architecture'
    fasta = arch/'source/MANE.GRCh38.v1.4.ensembl_rna.fna.gz'
    directory = dest/'issued'
    packet,receipt = directory/'starts.npz',directory/'issued.json'
    pins = {**reference.PINS,fasta:base.PINS[fasta.name]}
    sys.addaudithook(guard([*pins,arch/'issued/issued.json',arch/'issued/architecture.npz',
                            dest/'plan.md',packet,receipt]))
    if (digest(dest/'plan.md')!=PLAN or digest(REPO/'docs/repeat_systems_tissue_initiation_plan.md')!=PLAN
            or any(digest(k)!=v for k,v in pins.items())):
        raise ValueError('Changed plan or source')
    code = {k:digest(REPO/k) for k in CODE}
    source = inventory(arch/'issued',PRIOR,['architecture.npz'])['architecture.npz']
    with np.load(source) as f,np.load(reference.ATLAS) as a:
        genes,ids = a['genes'],a['hgnc_id']
        meta = {k:f[k] for k in ('genes','valid','transcript','features')}
        np.testing.assert_equal(meta['genes'],genes)
        np.testing.assert_equal(f['names'],base.NAMES)
    resources()
    with gzip.open(fasta,'rt') as f:
        values = leaders(meta,base.sequences(f))
    with reference.HGNC.open() as f:
        flags = members(genes,ids,csv.DictReader(f,delimiter='\t'))
    available = meta['valid']&(meta['features'][:,2]>0)
    if (len(genes)!=19301 or available.sum()!=18644 or not np.isfinite(values[available]).all()
            or not np.isnan(values[~available]).all() or {k:digest(REPO/k) for k in CODE}!=code):
        raise ValueError('Unexpected coverage or changed sources')
    directory.mkdir()
    with packet.open('xb') as f:
        np.savez_compressed(f,genes=genes,transcript=meta['transcript'],available=available,
                            features=values,groups=flags,leader_names=LEADER,group_names=GROUPS)
    note = dict(study=791,plan=PLAN,prior=PRIOR,sources={k.name:v for k,v in pins.items()},
                code=code,genes=len(genes),leaders=int(available.sum()),
                categories=dict(zip(GROUPS,flags.sum(0).tolist(),strict=True)),
                files={packet.name:digest(packet)})
    with receipt.open('x') as out:
        print(json.dumps(note,indent=2,allow_nan=False),file=out)
    print('Issued',digest(receipt))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
