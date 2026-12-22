"""966. Stable neighborhoods of cells with visible two-hour histories."""
import importlib.util
import json
from pathlib import Path
import sys
from xml.parsers.expat import ParserCreate

import numpy as np
import orjson
from scipy.spatial.distance import cdist
from scipy.special import expit
from scripts import systems_division_surprise as parent
from scripts import systems_division_renewal as b
from scripts import systems_division_trajectories as geometry
from scripts.repeat_live_observation import images
from scripts.systems_division_history import save
from scripts.systems_division_recalibration import assign
from scripts.systems_division_transitions import corrections, observed, odds

HOME = b.BASE/'2026-12-19-systems-division-neighborhood'
PLAN = '162c207b246ed3f3557e6f77eab158f51da6377eae89914c9ab1e9270b912866'
PRIOR = '21a5aaafce45491a9e3518d43679377aa37ec24630cda8cf75e7c0ac034ac1c5'
MODES = ('image','geometry','instant','birth','warning','self','field')
NAMES = tuple('neighborhood_'+k for k in (*MODES[:-1],'shifted','no_loss','local','order','levels','field'))
require = b.require


def previous(rel):
    return b.checked(parent.HOME/rel,b.manifest(parent.HOME/'SHA256SUMS',PRIOR)[rel])


def freeze(pin):
    require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_neighborhood_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    b.checked(geometry.PROJECTION,geometry.PROJECT)
    parent.freeze(b.digest(previous('frozen.sha256')))


def clemson(path,field,wanted):
    """No edges or track attributes. Keep only the enrolled current spots."""
    points=[]
    def visit(tag,row):
        if tag=='Spot' and int(row['ID']) in wanted:
            points.append((field,int(row['FRAME'])/4,int(row['ID']),float(row['POSITION_X']),
                           float(row['POSITION_Y']),float(row['AREA']),float(row['ELLIPSE_ASPECTRATIO'])))
    parser=ParserCreate()
    parser.StartElementHandler=visit
    with path.open('rb') as stream:
        parser.ParseFile(stream)
    return points


def granada(path,wanted):
    """Reuse the pinned study 329 projection, dropping fate fields as bytes."""
    source=b.checked(geometry.PROJECTION,geometry.PROJECT)
    spec=importlib.util.spec_from_file_location('paths329',source)
    projection=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(projection)
    with path.open('rb') as stream:
        head=stream.read(12_000_000)
        boundary=b', "annotations": ['
        offset=head.index(boundary)
        origin={}
        for image in orjson.loads(head[:offset]+b'}')['images']:
            v,t=image['video_id'],image['frame_id']
            origin[v]=min(origin.get(v,t),t)
        stream.seek(offset+len(boundary))
        for row in projection.project(stream):
            v,k=row['video_id'],row['id']
            if (v,k) not in wanted:
                continue
            require(row['category_id']==1,'Unexpected category')
            w,h=row['bbox'][2:]
            x,y=row['centroid']
            yield (v,(row['time_step']-origin[v])/2,k,1024*x,1024*y,row['area'],max(w,h)/min(w,h))


def match(x,f,key,records):
    """Join within recording. Global spot ids need not be unique."""
    index={(v,k):i for i,(v,k) in enumerate(zip(f,key,strict=True))}
    require(len(index)==len(x),'Nonunique enrollment')
    values=np.empty((len(x),4))
    for v,h,k,a,c,area,shape in records:
        i=index.pop((v,k),None)
        require(i is not None and x[i,0]==h and area>0 and shape>0,'Identity or clock mismatch')
        values[i]=(a,c,area,shape)
    require(not index and np.isfinite(values).all(),'Missing current geometry')
    np.testing.assert_allclose(np.log(values[:,2:]),x[:,15:17],rtol=1.e-6,atol=1.e-6)
    return values[:,:2]


def read(site):
    """Read observation packets and pilot labels only. No assessment file here."""
    tag='history_'+site
    files=json.loads(b.previous('inputs.json').read_text())['panels'][tag]['inputs']
    paths={Path(rel).name:b.checked(b.BASE/rel,pin) for rel,pin in files.items()}
    pilot,query=(b.load(paths[k+'.npz']) for k in ('pilot','query'))
    require(set(pilot)=={'field','key','x','lag'} and set(query)=={'field','key','x'},'Unexpected fields')
    clock=pilot['x'][:,0]
    require(clock.max()==46 and query['x'][:,0].min()==48,'Pilot cutoff')
    take=np.flatnonzero((clock>=24)&(clock%2==0))
    x,f,keys=(np.concatenate([pilot[k][take],query[k]]) for k in ('x','field','key'))
    x=x.astype(float)
    lag=pilot['lag'][take]
    rate=2 if site=='Granada' else 4
    b.states(lag,rate,'renewal')
    require(x.shape==(len(f),30) and np.isfinite(x).all(),'Incomplete covariates')
    # The 944 estimate and 938 offsets are identical to the data paths in 954.
    anchor=b.load(parent.parent.previous(site+'.npz'))
    forward=b.load(parent.parent.parent.previous(site+'.npz'))
    for packet in (anchor,forward):
        for k,r in [('hour',query['x'][:,0]),('key',query['key']),('field',query['field'])]:
            np.testing.assert_array_equal(packet[k],r)
    np.testing.assert_array_equal(anchor['names'],parent.parent.parent.NAMES)
    raw=forward['raw']
    require(raw.shape==(len(f),2) and np.isfinite(raw).all() and raw.min()>=0 and raw.max()<=1,'Offsets')
    rows=np.r_[take,np.arange(len(clock),len(clock)+len(query['key']))]
    item=tag+'.npz'
    history=parent.parent
    digest=b.manifest(history.HISTORY/'SHA256SUMS',history.SEQUENCE)[item]
    with np.load(b.checked(history.HISTORY/item,digest),allow_pickle=False) as archive:
        require(int(archive['train_n'])==len(clock) and archive['mask'][rows,:5].all(),'History boundary')
        for k,value in [('hour',x[:,0]),('key',keys),('field',f)]:
            np.testing.assert_equal(archive[k][rows],value)
        seq=archive['seq'][rows,:5].astype(float)
    np.testing.assert_allclose(seq[:,0,:2],x[:,15:17],atol=2.e-6,rtol=2.e-6)
    delta=seq[:,:,2:].copy()
    np.testing.assert_equal(delta[:,0],0.)
    speed=np.linalg.norm(np.diff(delta,axis=1),axis=2)
    np.testing.assert_allclose(np.c_[speed[:,0],speed[:,1:].mean(1),np.linalg.norm(delta[:,4],axis=1)],
                               x[:,23:26],atol=2.e-6,rtol=2.e-6)
    del pilot,query,seq
    if site=='Granada':
        records=granada(paths['transient.json'],set(zip(f,keys)))
    else:
        records=(r for v in np.unique(f) for r in clemson(paths[f'mdamb_FLD_{v}.xml'],v,set(keys[f==v])))
    return x,f,keys,match(x,f,keys,records),delta,raw,lag,anchor


def spatial(x,f,xy,delta,raw):
    """Each image has a different graph. Use all eligible peers except self."""
    n=len(x)
    require(x.shape==(n,30) and xy.shape==(n,2) and delta.shape==(n,5,2) and raw.shape==(n,2),'Spatial axes')
    motion=np.linalg.norm(np.diff(delta,axis=1),axis=2).sum(1)
    risks=np.c_[observed(raw),raw[:,1]]
    marks=np.c_[(x[:,2]>0)&(x[:,1]<=6),(x[:,1]>=18)*np.exp(-motion),risks/(risks+.1)]
    full=np.zeros((n,10))
    instant=np.zeros_like(full)
    for ix in images(f,x[:,0]):
        size=len(ix)
        if size==1:
            continue
        a=marks[ix]
        image=(a.sum(0)-a)/(size-1)
        scale=np.median(np.exp((x[ix,15]-x[ix,13])*.5))
        pos=xy[ix]/scale
        path=(pos[:,None]-delta[ix]).reshape(size,10)
        # Euclidean distance of the ten coordinates sums the five squared distances.
        for arr,points,den in ((instant,pos,8.),(full,path,40.)):
            w=np.exp(-cdist(points,points,metric='sqeuclidean')/den)
            np.fill_diagonal(w,0.)
            count=w.sum(1,keepdims=True)
            arr[ix,:4]=image
            arr[ix,4]=np.log1p(count[:,0])
            arr[ix,6:]=(w@a-image*count)/(3.+count)
        full[ix,5]=instant[ix,4]-full[ix,4]
    require(np.isfinite(full).all() and np.isfinite(instant).all(),'Invalid spatial information')
    return dict(image=full[:,:4],geometry=full[:,:6],instant=instant,birth=full[:,:8],
                warning=np.c_[full[:,:6],full[:,8:]],self=np.c_[full[:,:6],marks],field=full)


def forecast(maps,raw,lag,f,h,base):
    n=len(lag)
    require(np.array_equal(np.unique(h[:n]),np.arange(24,48,2)) and
            np.array_equal(np.unique(h[n:]),np.arange(48,72,2)),'Misaligned clock')
    naive,zero=corrections(raw,lag,f,None)
    heads={'zero':zero}
    forecasts={}
    def adjust(score):
        return expit(odds(base)+odds(observed(score))-odds(observed(naive)))
    for key in MODES:
        full,heads[key]=corrections(raw,lag,f,maps[key])
        forecasts[key]=adjust(full)
    rotated=maps['field'].copy()
    new=forecasts['field']
    order,levels=np.empty_like(base),np.empty_like(base)
    for ix in images(f[n:],h[n:]):
        rotated[n+ix,6:]=maps['field'][n+np.roll(ix,1),6:]
        levels[ix]=assign(base[ix],np.sort(new[ix])[::-1])
        order[ix]=assign(new[ix],np.sort(base[ix])[::-1])
    shift,control=corrections(raw,lag,f,rotated)
    require(control==heads['field'],'Shifting neighbors changed the fit')
    forecasts.update(shifted=adjust(shift),no_loss=adjust(np.c_[full[:,0],naive[:,1]]),
                     local=observed(full),order=order,levels=levels)
    matrix=np.column_stack([forecasts[k.removeprefix('neighborhood_')] for k in NAMES])
    require(np.isfinite(matrix).all() and matrix.min()>=0 and matrix.max()<=1,'Invalid probabilities')
    return matrix,heads


def issue(pin):
    freeze(pin)
    files={}
    for site in b.SITES:
        x,f,keys,xy,delta,raw,lag,anchor=read(site)
        base=anchor['pred'][:,-1]
        maps=spatial(x,f,xy,delta,raw)
        scores,heads=forecast(maps,raw,lag,f,x[:,0],base)
        path=HOME/(site+'.npz')
        with path.open('xb') as stream:
            np.savez(stream,pred=scores,names=NAMES,base=base,marks=maps['field'],
                     **{k:anchor[k] for k in ('key','hour','field','birth')})
        entry=dict(file=b.digest(path),pilot=len(lag),events=int((lag>0).sum()),interruptions=int((lag<0).sum()),
                   queries=len(base),support={})
        for name,subset in [('pilot',slice(len(lag))),('query',slice(len(lag),None))]:
            density=np.expm1(maps['field'][subset,4])
            entry['support'][name]=dict(percentiles=np.quantile(density,[.1,.5,.9]).tolist(),
                                         below_one=int((density<1).sum()),above_three=int((density>3).sum()))
        print(site,entry,flush=True)
        files[site]=dict(**entry,heads=heads)
        del x,f,keys,xy,delta,raw,lag,anchor,base,maps,scores
    freeze(pin)
    for site,entry in files.items():
        b.checked(HOME/f'{site}.npz',entry['file'])
        require(entry['queries']==b.SITES[site][0],'Missing forecast')
    release=dict(study=966,sites=files,names=NAMES,prior=PRIOR,sequence=parent.parent.SEQUENCE,lock=pin)
    print('Issued',save(HOME/'issued.json',release),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
