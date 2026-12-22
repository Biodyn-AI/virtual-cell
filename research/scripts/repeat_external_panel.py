"""Project one authorized split from the CAVA or Immuno blood panel.

The caller verifies the source files and the release stage before requesting
outcomes. Neither intake uses clinical labels, cell types or a second visit.
"""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import re

import h5py
import numpy as np

from scripts.repeat_matrix_projection import _real_count
from scripts.repeat_sparse_keys import INPUTS, TARGETS
from scripts.repeat_sparse_packets import project
from scripts.repeat_surface_data import input_order


SITES = ('CAVA','Immuno')


def present(value):
    return value is not None and value.strip().lower() not in ('','na','nan','none')


def unique(pairs):
    """Drop all copies, including the first occurrence of a repeated identifier."""
    records = {}
    for cell,fields in pairs:
        if present(cell):
            records[cell] = None if cell in records else fields
    return {k:v for k,v in records.items() if v is not None}


def cava_roster(folder):
    with gzip.open(folder/'GSE190570_Metadata.csv.gz','rt',encoding='utf-8-sig') as stream:
        rows = csv.DictReader(stream)
        assignments = [(r['Cell_Index'],(r['Pat_ID'],r['Plate_ID'],r['SampleTags'])) for r in rows]
    # Even a single conflicting metadata row invalidates the entire plate/tag.
    # Decide this before removing repeated IDs, matching cells or checking size.
    owners = defaultdict(set)
    for _,(person,group,tag) in assignments:
        if all(map(present,(person,group,tag))):
            owners[group,tag].add(person)
    identities,roster = {},{}
    for cell,(person,group,tag) in unique(assignments).items():
        if not present(person) or len(owners[group,tag])!=1:
            continue
        if identities.setdefault(person,(group,tag))!=(group,tag):
            raise ValueError('Ambiguous plate or sample tag')
        roster[cell] = person,group
    return roster


def cava_counts(folder,cells,markers):
    header = json.loads((folder/'cava.json').read_bytes())['headers']
    names = [name.split('|',1)[0] for name in header]
    if header[0]!='Cell_Index' or any(names.count(name)!=1 for name in INPUTS+TARGETS):
        raise ValueError('Missing or ambiguous CAVA marker')
    columns = [names.index(k) for k in markers]
    with gzip.open(folder/'GSE190570_Antibodies_Raw.csv.gz','rt',encoding='utf-8-sig') as stream:
        rows = csv.reader(stream)
        if next(rows,None)!=header:
            raise ValueError('CAVA feature dictionary changed')
        # Select raw strings before conversion. Unrequested target values may
        # be present on the same CSV lines but never enter the numeric parser.
        selected = unique((r[0],[r[j] for j in columns]) for r in rows if r and r[0] in cells)
    return {k:[_real_count(v.encode('ascii')) for v in values] for k,values in selected.items()}


def immuno_roster(folder):
    with (folder/'immuno_keys.tsv').open() as stream:
        rows = csv.DictReader(stream,delimiter='\t')
        records = unique((r['library']+'_'+r['barcode'],r) for r in rows)
    roster = {}
    for cell,row in records.items():
        person = row['specimen']
        if not all(present(row[k]) for k in ('library','barcode','specimen','visit')):
            continue
        if row['visit']!='baseline' or not person.endswith('-BLE1'):
            continue
        match = re.fullmatch(r'(XHLT2-POOL-DB\d+)-SCG\d+',row['library'])
        if not match:
            raise ValueError('Malformed Immuno library')
        roster[cell] = person,match[1]
    return roster


def immuno_counts(folder,cells,markers):
    manifest = json.loads((folder/'immuno.json').read_bytes())
    features = manifest['features']
    if (len(features)!=len(INPUTS+TARGETS)
            or any(not name.startswith('anti-human-'+marker+'-')
                   for name,marker in zip(features,INPUTS+TARGETS))):
        raise ValueError('Unexpected Immuno feature order')
    selected,seen = {},set()
    for name in manifest['files']:
        match = re.fullmatch(r'GSM\d+_(XHLT2-POOL-DB\d+-SCG\d+)_ADT\.h5',name)
        if not match or match[1] in seen:
            raise ValueError('Malformed or repeated Immuno library')
        seen.add(match[1])
        path = folder/name
        with h5py.File(path,'r') as handle:
            group = handle['matrix']
            ids = group['barcodes'].asstr()[:].tolist()
            labels = group['features/name'].asstr()[:].tolist()
        if (any(not k.startswith(match[1]+'_') for k in ids)
                or any(labels.count(k)!=1 for k in features)):
            raise ValueError('Unexpected Immuno cell or feature identifier')
        frequency = Counter(ids)
        columns = [j for j,k in enumerate(ids) if k in cells and frequency[k]==1]
        if not columns:
            continue
        rows = [labels.index(features[(INPUTS+TARGETS).index(k)]) for k in markers]
        # CSC point selection reads only the requested marker and cell addresses.
        counts = project({'h5':path},(len(labels),len(ids)),rows,columns)
        selected.update(zip((ids[j] for j in columns),counts,strict=True))
    return selected


def packets(folder,site,*,outcomes=False):
    """Yield person, group, eligible cell count and the requested packet."""
    if site not in SITES or type(outcomes) is not bool:
        raise ValueError('Require a known acquisition and a Boolean split')
    folder = Path(folder)
    roster,read = (cava_roster,cava_counts) if site=='CAVA' else (immuno_roster,immuno_counts)
    labels = roster(folder)
    groups,by_person = {},defaultdict(list)
    for cell,(person,group) in labels.items():
        if groups.setdefault(person,group)!=group:
            raise ValueError('Participant spans processing groups')
        by_person[person].append(cell)
    visible = read(folder,labels,INPUTS)
    chosen = {}
    for person,keys in by_person.items():
        ids = np.asarray([k for k in keys if k in visible])
        if len(ids)<896:
            continue
        inputs = np.asarray([visible[k] for k in ids],dtype=np.int32)
        order = input_order(f'{site}/{person}/{groups[person]}',ids,inputs)
        if len(order)>=896:
            chosen[person] = len(order),ids[order[:896]]

    # One additional pass for the requested targets across all participants.
    split = slice(128,None) if outcomes else slice(128)
    requested = {k for _,ids in chosen.values() for k in ids[split]}
    targets = read(folder,requested,TARGETS)
    if set(targets)!=requested:
        raise ValueError('Selected cell inventory changed')
    for person,(eligible,ids) in sorted(chosen.items()):
        packet = dict(ids=ids[128:],y=np.asarray([targets[k] for k in ids[split]],dtype=np.int32))
        if not outcomes:
            inputs = np.asarray([visible[k] for k in ids],dtype=np.int32)
            packet.update(reference_ids=ids[:128],x=inputs[:128],query=inputs[128:])
        yield person,groups[person],eligible,packet
