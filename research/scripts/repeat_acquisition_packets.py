"""Prepare permitted counts for each acquisition and release outcomes only after both banks."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.repeat_acquisition_keys import inventory, markers
from scripts.repeat_matrix_projection import project
from scripts.repeat_panel_holdout import digest, save
from scripts.repeat_reserve_packets import check_design
from scripts.repeat_surface_data import input_order


SITES = ('Chongqing','HCC')


def authorize(root):
    auth = json.loads((root/'authorized.json').read_bytes())
    if (set(auth['banks'])!=set(SITES) or not auth.get('verified') or not auth.get('utc')):
        raise ValueError('Require both verified forecast banks')
    for site in SITES:
        path = root/(site+'_bank.json')
        if digest(path)!=auth['banks'][site]:
            raise ValueError('Changed bank')
        bank = json.loads(path.read_bytes())
        records = json.loads((root/(site+'.json')).read_bytes())['donors']
        if (bank['nominee']!='antibody' or set(records)!=set(bank['entries'])
                or set(bank['cli'])!=set(records) or len(records)<15):
            raise ValueError('Incomplete numerical predictions')
        for token,entry in records.items():
            if digest(root/'calibration'/(token+'.npz'))!=entry['calibration_sha256']:
                raise ValueError('Calibration changed')


def packet(sources,root,gsm,sample,manifest,outcomes):
    site,person = sample['site'],sample['person']
    paths = {k:sources/site/Path(url).name for k,url in sample['urls'].items()}
    for key,path in paths.items():
        if manifest[key]['name']!=path.name or digest(path)!=manifest[key]['sha256']:
            raise ValueError('Changed source file')
    height,positions = markers(paths['features'],site)
    with gzip.open(paths['barcodes'],'rt') as stream:
        ids = np.array([line.rstrip('\n') for line in stream])
    if not len(ids) or any(not item or any(char.isspace() for char in item) for item in ids):
        raise ValueError('Missing or malformed cell IDs')
    # Neither copy of an ambiguous barcode may enter the paired or query panel.
    _,starts,counts = np.unique(ids,return_index=True,return_counts=True)
    unique = np.sort(starts[counts==1])
    repeated = len(ids)-len(unique)
    if repeated!=manifest['barcodes'].get('repeated_positions',0):
        raise ValueError('Unregistered duplicate barcode')
    shape = height,len(ids)
    visible = project(paths['matrix'],shape,positions[:20],np.arange(len(ids)))
    order = unique[input_order(f'{site}/{person}/{gsm}',ids[unique],visible[unique])]
    if len(order)<896:
        return None
    token = site+'-'+sha256(f'{site}/{person}'.encode()).hexdigest()[:16]
    descriptor = dict(pool=gsm,trial=site=='HCC' and person.startswith('B-'),
                      count=len(ids),eligible=len(order),repeated_positions=repeated)
    ref,query = order[:128],order[128:896]
    packet = dict(x=visible[ref],reference_ids=ids[ref],query=visible[query],ids=ids[query])
    if outcomes:
        with np.load(root/'calibration'/(token+'.npz')) as old:
            for k,v in packet.items():
                np.testing.assert_array_equal(old[k],v)
        packet = dict(ids=ids[query])
    packet['y'] = project(paths['matrix'],shape,positions[20:],query if outcomes else ref)
    return token,descriptor,packet


def extract(sources,root,site,outcomes=False):
    check_design(root)
    if outcomes:
        authorize(root)
    elif (root/'authorized.json').exists() or (root/'outcomes').exists():
        raise ValueError('Outcomes already released')
    archives = sources/'matrix.json'
    if digest(archives)!=(root/'matrix.sha256').read_text().split()[0]:
        raise ValueError('Unregistered source manifest')
    manifest = json.loads(archives.read_bytes())
    listing = inventory(sources)
    if set(listing)!=set(manifest) or site not in SITES:
        raise ValueError('Inconsistent source inventory')
    selected = {k:v for k,v in listing.items() if v['site']==site}
    folder = root/('outcomes' if outcomes else 'calibration')
    folder.mkdir(exist_ok=True)
    records = {}
    for gsm,sample in sorted(selected.items()):
        panel = packet(sources,root,gsm,sample,manifest[gsm],outcomes)
        if panel is None:
            continue
        token,entry,values = panel
        if token in records:
            raise ValueError('Duplicate participant')
        save(folder/(token+'.npz'),values)
        entry['calibration_sha256'] = digest(root/'calibration'/(token+'.npz'))
        records[token] = entry
    report = dict(site=site,initial=len(selected),eligible=len(records),donors=records)
    if len(records)<15:
        raise ValueError('Insufficient eligible participants')
    path = root/(site+'.json')
    if outcomes or path.exists():
        if json.loads(path.read_bytes())!=report:
            raise ValueError('Changed roster')
    else:
        path.write_text(json.dumps(report,indent=2)+'\n')
    print(site,folder.name,len(selected),len(records),sum(e['trial'] for e in records.values()),flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sources',type=Path)
    cli.add_argument('root',type=Path)
    cli.add_argument('site',choices=SITES)
    cli.add_argument('--outcomes',action='store_true')
    args = cli.parse_args()
    extract(args.sources,args.root,args.site,args.outcomes)
