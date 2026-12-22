"""Split NIH and XVIR by visible measurements before reading designated antibody targets."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import h5py
import numpy as np

from scripts import repeat_panel_eligibility as eligibility
from scripts.repeat_panel_projection import project
from scripts.repeat_surface_data import marker_indices
from scripts.repeat_xvir_keys import HDF5


SITES = ('NIH', 'Xvir')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def authorize(root):
    """Verify both numerical bank receipts and all immutable local calibration packets."""
    banks = json.loads((root/'authorized.json').read_bytes())['banks']
    if set(banks) != set(SITES):
        raise ValueError('Both study releases required')
    for site in SITES:
        bank = root/(site+'_bank.json')
        if digest(bank) != banks[site]:
            raise ValueError('Numerical bank changed')
        entries = json.loads(bank.read_bytes())['entries']
        info = json.loads((root/(site+'.json')).read_bytes())
        donors = info['donors']
        files = list((root/'calibration').glob(site+'-*.npz'))
        if (not donors or info['site'] != site or set(entries) != set(donors)
                or set(donors) != {p.stem for p in files}
                or any(not re.fullmatch('[a-f0-9]{64}', value) for value in entries.values())
                or any(digest(p) != donors[p.stem]['calibration_sha256'] for p in files)):
            raise ValueError('Incomplete bank or changed calibration')


def targets(sources, site, requested):
    """Read the seven target markers in lane order and restore the requested ID order."""
    pending = {key:i for i,key in enumerate(requested)}
    if len(pending) != len(requested):
        raise ValueError('Duplicate target ID')
    counts = np.empty((len(requested),7), dtype=np.int32)
    if site == 'NIH':
        _, files, expected = eligibility.read_metadata(sources/'metadata')
        lanes = {name:(batch,lane) for (batch,lane),name in files.items()}
    for path in eligibility.panels(sources,site,39 if site == 'NIH' else 49):
        with h5py.File(path,'r') as stream:
            if site == 'NIH':
                batch, lane = lanes[path.name]
                group = stream['matrix']
                columns = marker_indices(group['features/name'][:].astype(str))
                if columns != expected:
                    raise ValueError('NIH markers changed')
                ids = [f'{batch}/{lane}/{code}' for code in group['barcodes'].asstr()[:]]
            else:
                group = stream['unknown']
                names = group['gene_names'].asstr()[:].tolist()
                if any(names.count(marker) != 1 for marker in HDF5):
                    raise ValueError('XVIR markers changed')
                columns = [names.index(marker) for marker in HDF5]
                ids = group['barcodes'].asstr()[:]
            take = np.flatnonzero([key in pending for key in ids])
            if len(take):
                locations = [pending.pop(ids[i]) for i in take]
                counts[locations] = project(group,take,columns[20:])
    if pending:
        raise ValueError('Missing target IDs')
    return counts


def save(path, packet):
    if path.exists():
        with np.load(path) as old:
            if set(old.files) != set(packet):
                raise ValueError('Packet fields changed')
            for key, value in packet.items():
                np.testing.assert_array_equal(old[key],value)
        return
    temp = path.with_suffix('.partial')
    with temp.open('wb') as stream:
        np.savez_compressed(stream, **packet)
    temp.replace(path)


def run(sources, root, site, *, outcomes=False):
    if outcomes:
        authorize(root)
    reader = {'NIH':eligibility.nih, 'Xvir':eligibility.xvir}[site]
    rows, ids, x = reader(sources)
    selected = eligibility.select(site,rows,ids,x)
    if not selected:
        raise ValueError('No eligible participants')
    totals = Counter(rows)
    initial = len({row[0] for row in rows})
    info = dict(site=site, initial=initial, excluded=initial-len(selected), donors={})
    packets = {}
    for person, (sample,pool,indices,eligible) in selected.items():
        token = hashlib.sha256(f'{site}/{person}'.encode()).hexdigest()[:16]
        name = f'{site}-{token}'
        if len(indices)!=896 or len(set(ids[indices]))!=896 or name in packets:
            raise ValueError('Ambiguous participant or selected cells')
        ref, query = indices[:128], indices[128:]
        packet = dict(x=x[ref], reference_ids=ids[ref], query=x[query], ids=ids[query])
        record = dict(pool=str(pool), count=totals[person,sample,pool], eligible=eligible,
                      sample_sha256=hashlib.sha256(sample.encode()).hexdigest())
        if outcomes:
            path = root/'calibration'/(name+'.npz')
            record['calibration_sha256'] = digest(path)
            with np.load(path) as stored:
                for key, value in packet.items():
                    np.testing.assert_array_equal(value,stored[key])
            packet = dict(ids=ids[query])
        info['donors'][name] = record
        packets[name] = packet
    roster = root/(site+'.json')
    if outcomes and info != json.loads(roster.read_bytes()):
        raise ValueError('Participant roster changed')

    field = 'ids' if outcomes else 'reference_ids'
    requested = np.concatenate([p[field] for p in packets.values()])
    y = targets(sources,site,requested).reshape(len(packets),-1,7)
    folder = root/('outcomes' if outcomes else 'calibration')
    folder.mkdir(parents=True,exist_ok=True)
    for (name,packet), values in zip(packets.items(),y,strict=True):
        path = folder/(name+'.npz')
        save(path,dict(**packet,y=values))
        if not outcomes:
            info['donors'][name]['calibration_sha256'] = digest(path)
    if roster.exists():
        if info != json.loads(roster.read_bytes()):
            raise ValueError('Changed roster')
    else:
        roster.write_text(json.dumps(info,indent=2)+'\n')
    print(site,folder.name,len(packets),'participants',len(requested),'target rows',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('site',choices=SITES)
    parser.add_argument('--outcomes',action='store_true')
    args = parser.parse_args()
    run(args.sources,args.output,args.site,outcomes=args.outcomes)
