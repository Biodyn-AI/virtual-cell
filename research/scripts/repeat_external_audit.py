"""Rebuild one authorized split directly from public tables and compare saved packets."""
from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

import h5py
import numpy as np


MARKERS = 'CD3 CD25 CD27 CD45RO CD69 CD127 CD279 CD4 CD8 CD14 CD19 CD56 CD45RA'.split()
MAX_COUNT = np.iinfo(np.int32).max


def require(condition):
    if not condition:
        raise ValueError('External panel identity, count or split mismatch')


def unique(rows):
    """Keep neither copy of a repeated cell, even when its assignments agree."""
    seen,duplicates = {},set()
    for cell,value in rows:
        if cell in seen:
            duplicates.add(cell)
        seen[cell] = value
    for cell in duplicates:
        del seen[cell]
    return seen


def integer(value):
    try:
        n = Decimal(value)
    except InvalidOperation as error:
        raise ValueError('Invalid raw count') from error
    require(n.is_finite() and 0<=n<=MAX_COUNT and n==int(n))
    return int(n)


def cava(folder):
    with gzip.open(folder/'GSE190570_Metadata.csv.gz','rt',encoding='utf-8-sig',newline='') as f:
        metadata = [(r['Cell_Index'],(r['Pat_ID'],r['Plate_ID'],r['SampleTags'])) for r in csv.DictReader(f)]
    # A single conflicting assignment invalidates a whole tag, even if its cell
    # would later be discarded for missing counts or a duplicate identifier.
    owners = defaultdict(set)
    missing = {'','na','nan','none'}
    for _,(person,group,tag) in metadata:
        if all(k.strip().lower() not in missing for k in (person,group,tag)):
            owners[group,tag].add(person)
    joined = unique(metadata)
    source = folder/'GSE190570_Antibodies_Raw.csv.gz'
    headers = json.loads((folder/'cava.json').read_bytes())['headers']
    with gzip.open(source,'rt',encoding='utf-8-sig',newline='') as f:
        rows = csv.reader(f)
        require(next(rows)==headers and headers[0]=='Cell_Index')
        counts = Counter(row[0] for row in rows)
    columns = [k.split('|')[0] for k in headers]
    require(all(columns.count(k)==1 for k in MARKERS))
    ann,people = {},{}
    for cell,(person,group,tag) in joined.items():
        if counts[cell]!=1 or cell.strip().lower() in missing or owners[group,tag]!={person}:
            continue
        require(people.setdefault(person,(group,tag))==(group,tag))
        ann[cell] = (person,group)

    def project(needed,markers):
        indices = [columns.index(k) for k in markers]
        with gzip.open(source,'rt',encoding='utf-8-sig',newline='') as f:
            rows = csv.reader(f)
            require(next(rows)==headers)
            for row in rows:
                if row[0] in needed:
                    require(len(row)==len(headers))
                    yield row[0],np.array([integer(row[i]) for i in indices],dtype=np.int32)
    return ann,project


def h5_counts(matrix,ids,needed,features):
    """Use CSC coordinates to address only requested entries of the values dataset."""
    labels = matrix['features/name'].asstr()[:].tolist()
    require(all(labels.count(k)==1 for k in features))
    marker = np.full(len(labels),-1)
    marker[[labels.index(k) for k in features]] = np.arange(len(features))
    ptr = matrix['indptr'][:].astype(np.int64)
    index = matrix['indices'][:]
    require(len(ptr)==len(ids)+1 and ptr[0]==0 and (np.diff(ptr)>=0).all())
    require(ptr[-1]==len(index)==len(matrix['data']) and index.dtype.kind in 'iu')
    require(((0<=index)&(index<len(labels))).all())
    selected = np.array([cell in needed for cell in ids],dtype=bool)
    mask = np.repeat(selected,np.diff(ptr)) & (marker[index]>=0)
    rows = np.searchsorted(ptr[1:],np.flatnonzero(mask),side='right')
    cols = marker[index[mask]]
    require(len(np.unique(rows*len(features)+cols))==len(rows))
    values = matrix['data'][mask]
    require(values.dtype.kind in 'iuf' and ((0<=values)&(values<=MAX_COUNT)).all())
    require(np.array_equal(values,values.astype(np.int32)))
    output = np.zeros((len(ids),len(features)),dtype=np.int32)
    output[rows,cols] = values
    for i in np.flatnonzero(selected):
        yield ids[i],output[i]


def immuno(folder):
    spec = json.loads((folder/'immuno.json').read_bytes())
    labels = spec['features']
    require(len(labels)==13 and all(k.startswith('anti-human-'+m+'-') for k,m in zip(labels,MARKERS)))
    with (folder/'immuno_keys.tsv').open(newline='') as f:
        samples = unique((r['library']+'_'+r['barcode'],(r['library'],r['specimen'],r['visit']))
                         for r in csv.DictReader(f,delimiter='\t'))
    ann,libraries = {},{}
    for filename in spec['files']:
        require(Path(filename).name==filename)
        lib = filename.split('_')[1]
        require(re.fullmatch(r'XHLT2-POOL-DB\d+-SCG\d+',lib) and lib not in libraries)
        with h5py.File(folder/filename) as h:
            ids = h['matrix/barcodes'].asstr()[:].tolist()
        libraries[lib] = (filename,ids)
        for cell,n in Counter(ids).items():
            require(cell.startswith(lib+'_'))
            if n!=1 or cell not in samples:
                continue
            library,person,visit = samples[cell]
            require(library==lib and (visit=='baseline')==person.endswith('-BLE1'))
            if visit=='baseline':
                ann[cell] = (person,lib.split('-SCG')[0])

    def project(needed,markers):
        features = [labels[MARKERS.index(m)] for m in markers]
        for filename,ids in libraries.values():
            with h5py.File(folder/filename) as h:
                yield from h5_counts(h['matrix'],ids,needed,features)
    return ann,project


def audit(folder,site,roster,destination,*,outcomes=False):
    """The calling release guard controls when this function may read query targets."""
    require(site in ('CAVA','Immuno') and type(outcomes) is bool)
    dest = Path(destination)
    require(roster and {p.stem for p in dest.glob(site+'-*.npz')}==set(roster))
    ann,project = (cava if site=='CAVA' else immuno)(Path(folder))
    visible = dict(project(ann,MARKERS[:7]))
    require(visible.keys()==ann.keys())
    groups,cells = {},defaultdict(list)
    for cell,(person,pool) in ann.items():
        require(groups.setdefault(person,pool)==pool)
        if visible[cell].any():
            cells[person].append(cell)
    people = {person for person,ids in cells.items() if len(ids)>=896}
    require(len(people)==len(roster) and people=={r['person'] for r in roster.values()})
    packets,needed = {},set()
    for key,entry in roster.items():
        person = entry['person']
        pool = groups[person]
        require(entry['pool']==pool and entry['eligible']==len(cells[person]))
        prefix = f'surface-v1/{site}/{person}/{pool}/'.encode()
        ids = sorted(cells[person],key=lambda k:sha256(prefix+k.encode()).digest())
        refs,query = ids[:128],ids[128:896]
        packets[key] = dict(ids=np.asarray(query))
        if not outcomes:
            packets[key].update(reference_ids=np.asarray(refs),x=np.stack([visible[c] for c in refs]),
                                query=np.stack([visible[c] for c in query]))
        needed.update(query if outcomes else refs)
    targets = dict(project(needed,MARKERS[7:]))
    require(targets.keys()==needed)
    for key,expected in packets.items():
        expected['y'] = np.stack([targets[c] for c in expected['ids' if outcomes else 'reference_ids']])
        with np.load(dest/(key+'.npz'),allow_pickle=False) as saved:
            require(sorted(saved.files)==sorted(expected))
            for name,value in expected.items():
                actual = saved[name]
                require(actual.dtype.kind=='U' if value.dtype.kind=='U' else actual.dtype==np.int32)
                require(np.array_equal(actual,value))
    n = len(people)
    sizes = Counter(groups[k] for k in people)
    return dict(participants=n,visible_values=n*896*7,reference_values=n*128*6,
                query_cells=n*768,query_values=n*768*6 if outcomes else 0,batch_sizes=dict(sorted(sizes.items())))
