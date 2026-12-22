"""Recover fresh p21 receiving wells and exclude every previously enrolled pancreatic nucleus."""
import json
from pathlib import Path
import sys
import numpy as np
from repeat_p27_source import acquire,unc,cambridge
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def earlier_wells(folder):
    old=folder.parent/'p21_cambridge_external_93/field_geometry.json'
    previous=json.loads(old.read_text())
    return {plate:{row['well'] for row in g['fields']} for plate,g in previous['plates'].items()}


def earlier_cells(folder):
    rank=folder.parent/'p27_local_rank_99'
    p=rank/'unc_roster.npz';receipt=json.loads((rank/'source_restore.json').read_text())
    if receipt['rosters']['unc']!=digest(p):raise ValueError('Different archived UNC enrollment')
    with np.load(p) as b:return b['ids']


def disjoint(folder):
    source=folder.parent/'p21_cambridge_external_93';p27=folder.parent/'p27_local_rank_99'
    geometry=json.loads((folder/'field_geometry.json').read_text())['plates']
    earlier=earlier_wells(folder)
    if set(geometry)!=set(earlier) or len(geometry)!=28:raise ValueError('Different physical screen')
    new={plate:{r['well'] for r in g['fields']} for plate,g in geometry.items()}
    if any(len(w)!=1 or w&earlier[k] for k,w in new.items()):raise ValueError('Previously observed well')
    p27_plates=json.loads((p27/'field_geometry.json').read_text())['plates']
    if set(geometry)&set(p27_plates):raise ValueError('Different stains used the same plate barcode')
    old=earlier_cells(folder)
    with np.load(folder/'unc_roster.npz') as b:
        if np.intersect1d(old,b['ids']).size:raise ValueError('Previously enrolled pancreatic cell')
        n=len(b['ids'])
    for old_packet in (source/'cambridge_packet.npz',folder.parent/'p21_cambridge_paired_masks/cambridge_packet.npz'):
        with np.load(old_packet) as b:
            for field in set(b['fields']):
                line,plate,well,_=field.split('/')
                if well in new[plate]:raise ValueError('Earlier optical field appeared in new wells')
    save_json(folder/'disjoint.json',dict(cambridge_prior=digest(source/'field_geometry.json'),
              cambridge_current=digest(folder/'field_geometry.json'),excluded_p21_wells=sum(map(len,earlier.values())),
              fresh_p21_wells=sum(map(len,new.values())),p27_plate_overlap=0,p21_field_overlap=0,
              unc_prior=digest(p27/'unc_roster.npz'),unc_current=digest(folder/'unc_roster.npz'),
              excluded_pancreatic_cells=len(old),enrolled_pancreatic_cells=n,pancreatic_id_overlap=0,
              registration=digest(folder/'registration.md')))


if __name__=='__main__':
    mode,folder=sys.argv[1:3];folder=Path(folder).resolve()
    if mode=='acquire':acquire(folder,'p21',102,earlier_wells(folder))
    elif mode=='unc':unc(folder,102,earlier_cells(folder),'p21')
    elif mode=='cambridge':cambridge(folder,102,'p21')
    elif mode=='verify':disjoint(folder)
    else:raise ValueError(mode)
