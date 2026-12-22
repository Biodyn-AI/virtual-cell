"""Project the same signed native detections as 884, including short tracks."""
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import orjson
from scripts import division1040 as old
from scripts import systems_division_trajectories as geo
from scripts.systems_division_renewal import checked,digest,manifest

HOME = old.b.BASE/'2026-12-21-division-1058'
PLAN = 'd8e9d687f00437890d5c65cb78f73efd2da4ec09d56e1947472aca6507c64810'


def freeze(key,pin):
    assert __debug__
    for rel,value in manifest(HOME/(key+'.sha256'),pin).items():
        checked(HOME/rel,value)
        checked(Path(*Path(rel).parts[1:]),value)
    checked(Path('docs/division1058_plan.md'),PLAN)


def source(site):
    return json.loads(old.b.previous('inputs.json').read_text())['panels']['history_'+site]['inputs']


def granada(path):
    # Reuse the locked streaming projection removing retrospective fields before decoding.
    spec = importlib.util.spec_from_file_location('paths329',checked(geo.PROJECTION,geo.PROJECT))
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    frames,blocks = defaultdict(dict),defaultdict(bytearray)
    with path.open('rb') as stream:
        head = stream.read(12_000_000)
        delim = b', "annotations": ['
        offset = head.index(delim)
        for row in orjson.loads(head[:offset]+b'}')['images']:
            frames[row['video_id']][row['frame_id']] = row['id']
        origins = {k:min(f) for k,f in frames.items()}
        stream.seek(offset+len(delim))
        for a in parser.project(stream):
            v = a['video_id']
            t = a['time_step']-origins[v]
            if t>140 or a['category_id']!=1:
                continue
            assert frames[v][a['time_step']]==a['image_id']
            w,h = a['bbox'][2:]
            if min(w,h,a['area'])<=0:
                continue
            x,y = a['centroid']
            # Keep compact rows in memory until all (interleaved) videos are available.
            blocks[v].extend(orjson.dumps((t,a['id'],a['cell_id'],a['parent_label'],
                                           1024*x,1024*y,a['area'],max(w,h)/min(w,h)),
                                          option=orjson.OPT_APPEND_NEWLINE))
    for v in sorted(blocks):
        yield v,*parser.granada_graph([orjson.loads(row) for row in blocks.pop(v).splitlines()])


def geometry(obs,edges):
    values = np.array(sorted(row[:6] for row in obs),float)
    assert np.isfinite(values).all() and (values[:,4:]>0).all()
    index = {k:i for i,k in enumerate(values[:,1])}
    assert len(index)==len(obs)
    # Sorting by frame then ID makes the earlier end the smaller row index.
    arcs = {tuple(sorted((index[a],index[b]))) for a,b in edges if a in index and b in index}
    arcs = np.asarray(sorted(arcs),np.int32).reshape(-1,2)
    return values,arcs[values[arcs[:,1],0]-values[arcs[:,0],0]==1]


def project(site):
    raw = {Path(rel).name:checked(old.b.BASE/rel,pin)
           for rel,pin in source(site).items() if '/raw/' in rel}
    if site=='Granada':
        fields = granada(raw['transient.json'])
    else:
        fields = ((int(path.stem.split('_')[-1]),*geo.clemson(path)) for path in raw.values())
    arrays = {}
    for v,obs,edges in fields:
        assert 'obs'+str(v) not in arrays
        arrays['obs'+str(v)],arrays['arcs'+str(v)] = geometry(obs,edges)
    assert len(arrays)==2*old.b.SITES[site][1]
    path = HOME/'geometry'/(site+'_geometry.npz')
    with path.open('xb') as f:
        np.savez(f,**arrays)
    return dict(file=digest(path),detections=sum(len(v) for k,v in arrays.items() if k.startswith('obs')))


def main(pin):
    freeze('projection2',pin)
    (HOME/'geometry').mkdir()
    record = dict(plan=PLAN,lock=pin,parser=geo.PROJECT,sites={})
    for site in old.b.SITES:
        record['sites'][site] = project(site)
        print(site,record['sites'][site],flush=True)
    freeze('projection2',pin)
    print('Projected',old.save(HOME/'projected.json',record),flush=True)


if __name__=='__main__':
    main(sys.argv[1])
