"""Form a sparse panel per participant and release query counts only after both banks."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

import h5py
import numpy as np

from scripts.repeat_matrix_projection import project as matrix_market
from scripts.repeat_panel_holdout import digest, save
from scripts.repeat_panel_projection import project as csc
from scripts.repeat_reserve_packets import check_design
from scripts.repeat_sparse_keys import INPUTS, SITES, TARGETS, berlin_ids, inventory, markers
from scripts.repeat_surface_data import input_order


def authorize(root):
    auth = json.loads((root/'authorized.json').read_bytes())
    if set(auth['banks'])!=set(SITES) or not auth.get('verified') or not auth.get('utc'):
        raise ValueError('Require both verified forecast banks')
    expected = set()
    for site in SITES:
        path = root/(site+'_bank.json')
        if digest(path)!=auth['banks'][site]:
            raise ValueError('Changed bank')
        bank = json.loads(path.read_bytes())
        roster = json.loads((root/(site+'.json')).read_bytes())
        donors = roster['donors']
        if (roster['site']!=site or roster['eligible']!=len(donors) or len(donors)<15
                or bank['nominee']!='sparse'):
            raise ValueError('Incomplete numerical predictions')
        for field in ('entries','cli'):
            if (set(bank[field])!=set(donors)
                    or not all(re.fullmatch('[a-f0-9]{64}',v) for v in bank[field].values())):
                raise ValueError('Unmatched forecast or deployment digest')
        for token,entry in donors.items():
            if (not re.fullmatch(site+'-[a-f0-9]{16}',token)
                    or digest(root/'calibration'/(token+'.npz'))!=entry['calibration_sha256']):
                raise ValueError('Calibration changed')
        expected.update(donors)
    if {p.stem for p in (root/'calibration').glob('*.npz')}!=expected:
        raise ValueError('Unexpected calibration inventory')


def registered(sources,root,site):
    archive = sources/'matrix.json'
    if digest(archive)!=(root/'matrix.sha256').read_text().split()[0]:
        raise ValueError('Unregistered source manifest')
    manifest = json.loads(archive.read_bytes())
    listing = inventory(sources)
    expected = [sample['site']+'/'+Path(url).name for sample in listing.values()
                for url in sample['urls'].values()]
    if site not in SITES or len(expected)!=len(manifest) or set(expected)!=set(manifest):
        raise ValueError('Inconsistent source inventory')
    selected = {}
    for key,sample in listing.items():
        if sample['site']!=site:
            continue
        paths = {k:sources/site/Path(url).name for k,url in sample['urls'].items()}
        if any(digest(path)!=manifest[site+'/'+path.name] for path in paths.values()):
            raise ValueError('Changed source file')
        selected[key] = sample,paths
    return selected


def project(paths,shape,features,cells):
    if 'h5' not in paths:
        return matrix_market(paths['matrix'],shape,features,cells)
    with h5py.File(paths['h5'],'r') as source:
        group = source['matrix']
        if tuple(group['shape'][:])!=shape:
            raise ValueError('Berlin matrix dimensions disagree with feature and barcode lists')
        # The CSC reader resolves requested positions from index vectors and reads
        # only those addresses of matrix/data via an HDF5 point selection.
        # NumPy repeat requires signed lengths even for unsigned 10x pointers.
        matrix = {key:group[key] for key in ('shape','indices','data')}
        matrix['indptr'] = group['indptr'].astype('int64')
        return csc(matrix,cells,features)


def candidate(key,sample,paths,allowed):
    """Eligibility and cell selection use only the permitted seven visible counts."""
    site,person = sample['site'],sample['person']
    if site=='Berlin':
        with h5py.File(paths['h5'],'r') as source:
            ids = source['matrix/barcodes'][:].astype(str)
        if not allowed or not allowed.issubset(set(ids)):
            raise ValueError('Missing Berlin V1 PBMC barcodes')
        features = paths['h5']
    else:
        with gzip.open(paths['barcodes'],'rt') as stream:
            ids = np.array([line.rstrip('\n') for line in stream])
        features = paths['features']
    if not len(ids) or any(not item or any(char.isspace() for char in item) for item in ids):
        raise ValueError('Missing or malformed cell IDs')
    height,positions = markers(features,site)
    if len(set(positions))!=len(positions) or len(positions)!=len(INPUTS)+len(TARGETS):
        raise ValueError('Ambiguous sparse panel')
    shape = height,len(ids)
    _,starts,counts = np.unique(ids,return_index=True,return_counts=True)
    cells = np.sort(starts[counts==1])
    repeated = len(ids)-len(cells)
    if site=='Berlin':
        cells = np.array([i for i in cells if ids[i] in allowed],dtype=int)
    if len(cells)<896:
        return None
    visible = project(paths,shape,positions[:len(INPUTS)],cells)
    order = input_order(f'{site}/{person}/{key}',ids[cells],visible)
    if len(order)<896:
        return None
    batch = sample['batch']
    entry = dict(source_key=key,batch=batch,pool=batch,count=len(ids),
                 repeated_positions=repeated,eligible=len(order))
    ref,query = order[:128],order[128:896]
    packet = dict(x=visible[ref],reference_ids=ids[cells[ref]],query=visible[query],ids=ids[cells[query]])
    return entry,packet,(paths,shape,positions[len(INPUTS):],cells[order[:896]])


def extract(sources,root,site,outcomes=False):
    if not __debug__:
        raise ValueError('Require active design verification assertions')
    check_design(root)
    if outcomes:
        authorize(root)
    elif (root/'authorized.json').exists() or (root/'outcomes').exists():
        raise ValueError('Outcomes already released')
    samples = registered(sources,root,site)
    masks = berlin_ids(sources) if site=='Berlin' else {}
    selected = {}
    for key in sorted(samples,key=lambda k:(samples[k][0]['rank'],k)):
        sample,paths = samples[key]
        person = sample['person']
        if person in selected:
            continue
        panel = candidate(key,sample,paths,masks[key] if site=='Berlin' else None)
        if panel is not None:
            selected[person] = panel
    if len(selected)<15:
        raise ValueError('Insufficient eligible participants')

    # Reconstruct the entire roster and all previously visible arrays before
    # accessing even one query outcome. Never combine visits of the same person.
    initial = len({sample['person'] for sample,_ in samples.values()})
    records,pending = {},{}
    roster = root/(site+'.json')
    for person,(entry,packet,projection) in selected.items():
        token = site+'-'+sha256(f'{site}/{person}'.encode()).hexdigest()[:16]
        if token in records:
            raise ValueError('Participant token collision')
        path = root/'calibration'/(token+'.npz')
        if outcomes or path.exists():
            entry['calibration_sha256'] = digest(path)
            with np.load(path) as old:
                for k,v in packet.items():
                    np.testing.assert_array_equal(old[k],v)
        if outcomes:
            packet = dict(ids=packet['ids'])
        records[token] = entry
        pending[token] = packet,projection
    report = dict(site=site,initial=initial,eligible=len(records),donors=records)
    if (outcomes or roster.exists()) and json.loads(roster.read_bytes())!=report:
        raise ValueError('Changed participant selection')
    folder = root/('outcomes' if outcomes else 'calibration')
    folder.mkdir(exist_ok=True)
    for token,(packet,(paths,shape,targets,cells)) in pending.items():
        packet['y'] = project(paths,shape,targets,cells[128:] if outcomes else cells[:128])
        path = folder/(token+'.npz')
        save(path,packet)
        if not outcomes:
            records[token]['calibration_sha256'] = digest(path)
    if roster.exists():
        if json.loads(roster.read_bytes())!=report:
            raise ValueError('Changed roster')
    else:
        roster.write_text(json.dumps(report,indent=2)+'\n')
    print(site,folder.name,initial,len(records),flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sources',type=Path)
    cli.add_argument('root',type=Path)
    cli.add_argument('site',choices=SITES)
    cli.add_argument('--outcomes',action='store_true')
    args = cli.parse_args()
    extract(args.sources,args.root,args.site,args.outcomes)
