"""Make one calibrated panel per participant and processing group in family 211."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import re

import h5py
import numpy as np

from scripts.repeat_panel_holdout import digest, save
from scripts.repeat_reserve_data import project, select
from scripts.repeat_reserve_keys import load_keys
from scripts.repeat_surface_data import marker_indices
from scripts.repeat_surface_evaluate import verify_stage
from scripts.repeat_surface_transfer_data import column, map_panel


ARCHIVES = {
    'Newcastle': ('haniffa.h5ad','ec48f328f2e884c23376c8aa1f26041e11625762be5c30b0bd0869aa8bb1a334'),
    'MGB': ('GSE309086_acute_all_adt.h5ad','d68ff1a3071ce0c3d11634cdee248488d6fa8abb01407642cd56aaf636be18d7')}
FEATURES = '0e91f9d2c15947583cc29d075d47733de8c22eb05f1752889ae6c92fdef07042'


def check_design(root):
    record = verify_stage(root,'design')
    if record['stage']!='design' or record!=json.loads((root/'design_verified.json').read_bytes()):
        raise ValueError('Missing design verification')
    for line in (root/'design.sha256').read_text().splitlines():
        sha,k = line.split('  ',1)
        if k.startswith('design/') and digest(Path(k[7:]))!=sha:
            raise ValueError('Design changed after freeze')


def authorize(root):
    banks = json.loads((root/'authorized.json').read_bytes())['banks']
    if set(banks)!=set(ARCHIVES):
        raise ValueError('Both acquisitions required')
    for site in ARCHIVES:
        path = root/(site+'_bank.json')
        if digest(path)!=banks[site]:
            raise ValueError('Numerical bank changed')
        bank = json.loads(path.read_bytes())
        if bank['nominee']!='population' or len(bank['entries'])<15:
            raise ValueError('Incomplete contest')
        donors = json.loads((root/(site+'.json')).read_bytes())['donors']
        if sorted(donors)!=sorted(bank['entries']):
            raise ValueError('Roster changed')
        for person,info in donors.items():
            if digest(root/'calibration'/(person+'.npz'))!=info['calibration_sha256']:
                raise ValueError('Changed calibration')


def mgb_metadata(obs):
    def category(key):
        codes = obs[key+'/codes'][:]
        if codes.min()<0:
            raise ValueError('Missing category')
        return obs[key+'/categories'].asstr()[:][codes]

    measured = category('adt_status')=='measured'
    if not np.array_equal(obs['has_adt'][:],measured):
        raise ValueError('Inconsistent tags')
    rows = np.flatnonzero(measured & (category('time_point')=='D0'))
    keys = list(zip(*(category(k)[rows] for k in ('donor','sample_id','batch')),strict=True))
    for person,sample,batch in set(keys):
        if not person or not sample or not re.fullmatch('batch[0-9]+[ab]?',batch):
            raise ValueError('Unknown batch or participant')
    if len({s for _,s,_ in keys})!=len({(p,s) for p,s,_ in keys}):
        raise ValueError('Ambiguous specimen')
    return rows,keys


def metadata(sources, f, site):
    obs = f['obs']
    if site=='MGB':
        raw = f['raw/X']
        rows,keys = mgb_metadata(obs)
        ref = sources/'GSE309086_feature_reference_acute.csv.gz'
        if digest(ref)!=FEATURES:
            raise ValueError('Unexpected feature reference')
        with gzip.open(ref,'rt') as stream:
            features = list(csv.DictReader(stream))
        indices = marker_indices([r['name'] for r in features])
        labels = f['raw/var/id'].asstr()[:].tolist()
        required = [features[i]['id'].removeprefix('ADT_') for i in indices]
        if any(labels.count(k)!=1 for k in required) or len(set(required))!=27:
            raise ValueError('Ambiguous antibody mapping')
        positions = [labels.index(k) for k in required]
    else:
        raw = f['layers/raw']
        rows = np.flatnonzero((column(obs,'Site')=='Ncl') & (column(obs,'Resample')=='Initial')
                              & np.isin(column(obs,'time_after_LPS'),['','nan']))
        specimens = column(obs,'sample_id')[rows]
        mapping = load_keys(sources/'newcastle_keys.json')
        if set(specimens)!=set(mapping):
            raise ValueError('Unknown Newcastle participant')
        keys = [(mapping[s],s,s) for s in specimens]
        labels = f['var/_index'].asstr()[:].tolist()
        positions = map_panel('Cambridge',labels,column(f['var'],'feature_types')=='Antibody Capture')
    ids = obs[obs.attrs['_index']][:].astype(str)
    if (len(rows)!={'MGB':888340,'Newcastle':403446}[site] or len(set(ids[rows]))!=len(rows)
            or tuple(raw.attrs['shape'])!=(len(ids),len(labels))):
        raise ValueError('Unexpected archive shape or metadata')
    return raw,rows,keys,ids[rows],positions


def extract(sources,root,site,outcomes=False):
    check_design(root)
    if outcomes:
        authorize(root)
    elif (root/'authorized.json').exists() or (root/'outcomes').exists():
        raise ValueError('Receiving outcomes already released')
    filename,sha = ARCHIVES[site]
    if digest(sources/filename)!=sha:
        raise ValueError('Archive hash mismatch')
    info = dict(site=site,archive_sha256=sha,donors={})
    roster = root/(site+'.json')
    packets = {}
    with h5py.File(sources/filename,'r') as f:
        raw,rows,keys,ids,markers = metadata(sources,f,site)
        visible = project(raw,rows,markers[:20])
        info['initial'] = len({key[0] for key in keys})
        info['eligible'],selected = select(site,keys,ids,visible)
        if info['initial']!={'MGB':326,'Newcastle':56}[site] or len(selected)<15:
            raise ValueError('Insufficient eligible participants or incorrect metadata')
        target_rows = []
        for name,entry in sorted(selected.items()):
            positions = entry.pop('indices')
            ref,query = positions[:128],positions[128:]
            target_rows.append(rows[query if outcomes else ref])
            packet = dict(x=visible[ref],reference_ids=ids[ref],query=visible[query],ids=ids[query])
            if outcomes:
                path = root/'calibration'/(name+'.npz')
                entry['calibration_sha256'] = digest(path)
                with np.load(path) as old:
                    for k,v in packet.items():
                        np.testing.assert_array_equal(old[k],v)
                packet = dict(ids=ids[query])
            info['donors'][name] = entry
            packets[name] = packet
        if outcomes and info!=json.loads(roster.read_bytes()):
            raise ValueError('Changed selection')
        targets = project(raw,np.concatenate(target_rows),markers[20:]).reshape(len(packets),-1,7)
    folder = root/('outcomes' if outcomes else 'calibration')
    folder.mkdir(exist_ok=True)
    for (name,packet),values in zip(packets.items(),targets,strict=True):
        dest = folder/(name+'.npz')
        save(dest,dict(**packet,y=values))
        if not outcomes:
            info['donors'][name]['calibration_sha256'] = digest(dest)
    if roster.exists():
        if info!=json.loads(roster.read_bytes()):
            raise ValueError('Changed manifest')
    else:
        roster.write_text(json.dumps(info,indent=2)+'\n')
    print(site,folder.name,info['initial'],info['eligible'],len(packets),flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sources',type=Path)
    cli.add_argument('root',type=Path)
    cli.add_argument('site',choices=ARCHIVES)
    cli.add_argument('--outcomes',action='store_true')
    args = cli.parse_args()
    extract(args.sources,args.root,args.site,args.outcomes)
