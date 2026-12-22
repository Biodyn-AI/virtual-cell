"""Project paired cells or jointly authorized query measurements for the two new sites."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

import h5py
import numpy as np

from scripts.repeat_additional_keys import SITES, assign_hto, inventory
from scripts.repeat_panel_holdout import digest, save
from scripts.repeat_reserve_packets import check_design
from scripts.repeat_sparse_packets import project
from scripts.repeat_surface_data import input_order


MINIMUM = 15


def authorize(root):
    auth = json.loads((root/'authorized.json').read_bytes())
    if set(auth['banks'])!=set(SITES) or not auth.get('verified') or not auth.get('utc'):
        raise ValueError('Both banks must be verified')
    expected = set()
    for site in SITES:
        path = root/(site+'_bank.json')
        if digest(path)!=auth['banks'][site]:
            raise ValueError('Changed forecast bank')
        bank = json.loads(path.read_bytes())
        roster = json.loads((root/(site+'.json')).read_bytes())
        donors = roster['donors']
        if (roster['site']!=site or roster['eligible']!=len(donors) or len(donors)<MINIMUM
                or bank['nominee']!='pooled'):
            raise ValueError('Incomplete numerical predictions')
        for field in ('entries','cli'):
            if (set(bank[field])!=set(donors)
                    or not all(re.fullmatch('[a-f0-9]{64}',v) for v in bank[field].values())):
                raise ValueError('Unmatched forecast or deployment digest')
        for token,entry in donors.items():
            if (not re.fullmatch(site+'-[a-f0-9]{16}',token)
                    or digest(root/'calibration'/(token+'.npz'))!=entry['calibration_sha256']):
                raise ValueError('Changed calibration')
        expected.update(donors)
    if {p.stem for p in (root/'calibration').glob('*.npz')}!=expected:
        raise ValueError('Unexpected calibration inventory')


def manifest(samples):
    return sorted(f"{sample['sha256'][k]}  {sample['site']}/{Path(url).name}"
                  for sample in samples.values() for k,url in sample['urls'].items())


def select(gsm,sample,paths):
    shape = sample['shape']
    site = sample['site']
    if site=='Miami':
        with h5py.File(paths['h5'],'r') as handle:
            ids = handle['matrix/barcodes'][:].astype(str)
    else:
        with gzip.open(paths['barcodes'],'rt') as stream:
            ids = np.asarray(stream.read().splitlines())
    if len(ids)!=shape[1] or any(not v or len(v.split())!=1 or v.strip()!=v for v in ids):
        raise ValueError('Invalid barcode inventory')
    _,inverse,counts = np.unique(ids,return_counts=True,return_inverse=True)
    valid = np.flatnonzero(counts[inverse]==1)
    if len(valid)<896:
        return
    if site=='Melbourne':
        labels = assign_hto(project(paths,shape,sample['hto'],valid),sample['tags'])
        valid,labels = valid[labels!=''],labels[labels!='']
    else:
        labels = np.full(len(valid),sample['people'][0])
    if len(valid)<896:
        return
    measured = project(paths,shape,sample['markers'][:7],valid)
    for person in sample['people']:
        index = np.flatnonzero(labels==person)
        order = input_order(f'{site}/{person}/{gsm}',ids[valid[index]],measured[index])
        if len(order)<896:
            continue
        token = site+'-'+sha256(f'{site}/{person}'.encode()).hexdigest()[:16]
        batch = sample['batch']
        # One Melbourne matrix represents six separately tagged specimens at day zero.
        entry = dict(source_key=gsm+'/'+token,batch=batch,pool=batch,count=len(index),eligible=len(order))
        subset = index[order[:896]]
        addresses = valid[subset]
        packet = dict(x=measured[subset[:128]],query=measured[subset[128:]],
                      reference_ids=ids[addresses[:128]],ids=ids[addresses[128:]])
        yield token,entry,packet,addresses


def extract(sources,root,site,*,outcomes=False):
    if not __debug__ or site not in SITES:
        raise ValueError('Require a registered site and active checks')
    check_design(root)
    if outcomes:
        authorize(root)
    elif (root/'authorized.json').exists() or (root/'outcomes').exists():
        raise ValueError('Outcomes already released')
    catalog = inventory(sources)
    if sorted((root/'matrix.sha256').read_text().splitlines())!=manifest(catalog):
        raise ValueError('Incorrect source manifest')
    records,packets,paths = {},{},{}
    groups = defaultdict(list)
    initial = 0
    for gsm,sample in catalog.items():
        if sample['site']!=site:
            continue
        initial += len(sample['people'])
        files = {k:sources/site/Path(url).name for k,url in sample['urls'].items()}
        if {k:digest(f) for k,f in files.items()}!=sample['sha256']:
            raise ValueError('Changed measurement file')
        paths[gsm] = files
        for token,entry,packet,addresses in select(gsm,sample,files):
            if token in records:
                raise ValueError('Duplicate participant')
            records[token] = entry
            packets[token] = packet
            groups[gsm].append((token,addresses))
    if len(records)<MINIMUM:
        raise ValueError('Insufficient eligible participants')
    report = dict(site=site,initial=initial,eligible=len(records),donors=records)
    roster = root/(site+'.json')
    if outcomes:
        for token,entry in records.items():
            ref = root/'calibration'/(token+'.npz')
            entry['calibration_sha256'] = digest(ref)
            with np.load(ref) as saved:
                for k,v in packets[token].items():
                    np.testing.assert_array_equal(saved[k],v)
        if report!=json.loads(roster.read_bytes()):
            raise ValueError('Participant or cell selection changed')
        authorize(root)
    # Batch matrix loads by GSM, projecting only the permitted positions.
    folder = root/('outcomes' if outcomes else 'calibration')
    folder.mkdir(exist_ok=True)
    part = slice(128,None) if outcomes else slice(128)
    for gsm,items in groups.items():
        cells = np.stack([indices[part] for _,indices in items]).ravel()
        if len(set(cells))!=len(cells):
            raise ValueError('Reused cell in a pooled specimen')
        sample = catalog[gsm]
        counts = project(paths[gsm],sample['shape'],sample['markers'][7:],cells)
        for (token,_),y in zip(items,np.split(counts,len(items)),strict=True):
            packet = packets[token]
            if outcomes:
                packet = dict(ids=packet['ids'])
            path = folder/(token+'.npz')
            save(path,dict(**packet,y=y))
            if not outcomes:
                records[token]['calibration_sha256'] = digest(path)
    if not roster.exists():
        roster.write_text(json.dumps(report,indent=2)+'\n')
    if json.loads(roster.read_bytes())!=report:
        raise ValueError('Inconsistent saved roster')
    print(site,folder.name,initial,len(records),flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sources',type=Path)
    cli.add_argument('root',type=Path)
    cli.add_argument('site',choices=SITES)
    cli.add_argument('--outcomes',action='store_true')
    args = cli.parse_args()
    extract(args.sources,args.root,args.site,outcomes=args.outcomes)
