"""Check native p21 forecast order and exact source repeats without opening a future measurement."""
import json
from pathlib import Path
import sys
import time

import numpy as np
from repeat_p21_probability109_originals import GROUPS
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def review(path):
    side=path.with_suffix('.json')
    meta=json.loads(side.read_text());root=side.parent.parent;group,engine=path.stem.rsplit('_',1)
    if meta['bank']!=digest(path):raise ValueError('Native forecast receipt changed')
    packet=root/(group+'_public_input.npz')
    if digest(packet)!=meta['packet']:raise ValueError('Forecast roster or earlier values changed')
    with np.load(path) as b,np.load(packet) as ip:
        cube=b['full_quantiles'];p=b['quantiles'];ids=b['ids'];np.testing.assert_equal(ip['ids'],ids)
        np.testing.assert_equal(cube[:,:,-1],b['terminal'])
        indices=[np.flatnonzero(abs(p-v)<1e-7).item() for v in np.arange(1,10)/10]
        for j in range(0,len(ids),64):
            block=root/'public_raw'/engine/group/(str(j)+'.npz')
            if digest(block)!=meta['chunks'][block.name]:raise ValueError('Original repeat changed')
            with np.load(block) as raw:
                np.testing.assert_equal(raw['ids'],ids[j:j+64]);np.testing.assert_equal(raw['native'],raw['repeat'])
                np.testing.assert_equal(raw['native'],cube[j:j+64]);np.testing.assert_equal(raw['quantiles'],p)
        dif=np.diff(cube,axis=1);dec=np.diff(cube[:,indices,-1],axis=1)
        return dict(source=digest(side),bank=meta['bank'],rows=len(ids),native_levels=len(p),raw_repeated_values=cube.size,
            previous_reference_values=meta['reference'],native_adjacent_comparisons=int(dif.size),native_crossings=int((dif<0).sum()),
            native_cells_with_any_crossing=int((dif<0).any(axis=(1,2)).sum()),maximum_native_inversion=float(np.maximum(-dif,0).max()),
            scored_terminal_decile_comparisons=int(dec.size),scored_terminal_decile_crossings=int((dec<0).sum()),
            scored_cells_with_crossing=int((dec<0).any(1).sum()),maximum_terminal_decile_inversion=float(np.maximum(-dec,0).max()))


def run(stage):
    scope=[(g,e) for e in ('chronos2','chronos3') for g in GROUPS];out=stage/'quantile_audit';out.mkdir(exist_ok=True)
    records={}
    while len(records)<len(scope):
        for g,e in scope:
            key=g+'_'+e;p=stage/'public'/(key+'.npz');r=out/(key+'.json')
            if key in records or not p.with_suffix('.json').is_file():continue
            record=review(p);save_json(r,record);records[key]=record
        if len(records)<len(scope):time.sleep(20)
    save_json(out/'verified.json',dict(groups=records,receiving_values_accessed=0,
                                      total_native_values=sum(v['raw_repeated_values'] for v in records.values())))


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
