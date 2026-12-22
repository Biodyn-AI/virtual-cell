"""Issue an external MCF7 EGF-only reference without using MCF10A outcomes."""
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

from scripts import competitive_erbb_rna as old

DOSES = (.1,.5,1.,10.)
MINUTES = (5,10,15,30,45,60,90)
PLAN = '32d3d12a6bd6ebc850538575bb71890262b93e59c3887e10a2342757797caa5b'
NOTE = 'd5d5a9a5295e0cb188acbd0b28e745e7b656e93402e935849aa32a1f049db85c'
GENES = 'bf13fbe0d78c53e161584415041862351eb34dcf663d34ad2db36784891df401'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def annotations(root,name):
    with old.read_source(root,name) as rows:
        names = next(line for line in rows if line.startswith('ID\t')).rstrip('\n').split('\t')
        return [(r['ID'],r['Gene symbol']) for r in csv.DictReader(rows,fieldnames=names,delimiter='\t')]


def consensus(left,right,panel):
    def unique(rows):
        counts = Counter(k for k,g in rows)
        return {k:g for k,g in rows if counts[k]==1 and g in panel and not k.endswith('_x_at')}
    a,b = unique(left),unique(right)
    return {k:g for k,g in a.items() if b.get(k)==g}


def schedule(titles,ids):
    if (len(titles)!=len(ids) or len(titles)!=len(set(titles)) or len(set(ids))!=len(ids)):
        raise ValueError('Ambiguous titles or samples')
    control = titles.index('MCF7_dose_control_for_EGF')
    columns = {}
    for i,d in enumerate(DOSES):
        for j,t in enumerate(MINUTES):
            if (d,t)!=(10,60):
                columns[i,j] = titles.index(f'MCF7_dose_EGF_{d}nM_{t}min')
    observed = [ids[k] for k in columns.values()]
    if (ids[control]!='GSM148516' or observed!=['GSM'+str(148518+i) for i in range(27)]
            or sum('EGF' in name for name in titles)!=28):
        raise ValueError('Unexpected EGF design or identity')
    return control,columns


def aggregate(genes,mapping,rows,baseline,columns):
    seen = set()
    valid = defaultdict(list)
    for row in rows:
        key = row[0]
        if key=='!series_matrix_table_end':
            break
        if key not in mapping:
            continue
        if key in seen:
            raise ValueError('Repeated probe row')
        seen.add(key)
        # Parse only the EGF intensities and their single dedicated control.
        values = np.array([float(row[1+j]) for j in [baseline,*columns.values()]])
        if np.all(np.isfinite(values)&(values>0)):
            fold = np.log2(values[1:])-np.log2(values[0])
            valid[mapping[key]].append((key,fold))
    y = np.full((len(genes),len(DOSES),len(MINUTES)),np.nan)
    strict = np.full_like(y,np.nan)
    count = np.zeros(len(genes),int)
    dose,clock = np.array(list(columns)).T
    for i,g in enumerate(genes):
        obs = valid.get(g,[])
        if obs:
            count[i] = len(obs)
            y[i,dose,clock] = np.median([v for k,v in obs],axis=0)
            unique = [v for k,v in obs if re.fullmatch(r'\d+_at',k)]
            if len(unique)==1:
                strict[i,dose,clock] = unique[0]
    mask = np.zeros(y.shape[1:],bool)
    mask[dose,clock] = True
    return dict(y=y,strict=strict,count=count,measured=mask)


def issue(folder,prior):
    if (digest(folder/'plan.md')!=PLAN or digest(folder/'metadata_note.md')!=NOTE
            or digest(prior)!=GENES):
        raise ValueError('Changed plan or identity axis')
    with np.load(prior) as data:
        genes = data['genes']
    if len(genes)!=19301 or len(set(genes))!=len(genes):
        raise ValueError('Unexpected gene roster')
    raw = folder/'raw'
    mapping = consensus(annotations(raw,'GPL571'),annotations(raw,'GPL570'),set(genes))
    with old.read_source(raw,'GSE6462') as file:
        fields = {}
        for line in file:
            if line.startswith('!series_matrix_table_begin'):
                break
            if line.startswith(('!Sample_title\t','!Sample_geo_accession\t','!Sample_platform_id\t')):
                key,*fields_row = next(csv.reader([line],delimiter='\t'))
                fields[key] = fields_row
        ids = fields['!Sample_geo_accession']
        control,columns = schedule(fields['!Sample_title'],ids)
        rows = csv.reader(file,delimiter='\t')
        if next(rows)!=['ID_REF',*ids] or set(fields['!Sample_platform_id'])!={'GPL571'}:
            raise ValueError('GSM or platform mismatch')
        packet = aggregate(genes,mapping,rows,control,columns)
    verified = [ids[j] for j in [control,*columns.values()]]
    older = old.probes(raw,set(genes))
    live,obs,_,samples = old.arrays(raw,'GSE6462','EGF',mapping)
    if samples!=verified or len(live)!=27 or len(obs)!=np.count_nonzero(packet['count']):
        raise ValueError('Difference from earlier EGF reader')
    for i,g in enumerate(genes):
        if g in obs:
            np.testing.assert_array_equal(packet['y'][i][packet['measured']],obs[g])
    dest = folder/'issued'
    dest.mkdir()
    with (dest/'reference.npz').open('xb') as f:
        np.savez_compressed(f,genes=genes,doses=DOSES,minutes=MINUTES,**packet)
    with (dest/'probes.tsv').open('x') as f:
        print('probe','gene',sep='\t',file=f)
        for k,g in sorted(mapping.items()):
            print(k,g,sep='\t',file=f)
    record = dict(plan=PLAN,note=NOTE,axis=GENES,series='GSE6462',sample_ids=verified,
                  sources={k:old.INPUTS[k] for k in ('GSE6462','GPL570','GPL571')},
                  probes=len(mapping),genes=len(obs),strict=int(np.isfinite(packet['strict'][:,0,0]).sum()),
                  repeated_protocol_difference=len(set(mapping.items())^set(older.items())),
                  implementation=digest(Path(__file__)),earlier=digest(Path(old.__file__)),
                  files={k:digest(dest/k) for k in ('reference.npz','probes.tsv')})
    with (dest/'issued.json').open('x') as out:
        print(json.dumps(record,indent=2),file=out)
    print(record['genes'],record['strict'],record['probes'],record['repeated_protocol_difference'])
    print(digest(dest/'issued.json'))


if __name__=='__main__':
    issue(*map(Path,sys.argv[1:]))
