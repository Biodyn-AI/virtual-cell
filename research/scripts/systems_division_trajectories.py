"""884. Pose trajectories from time-local annotation geometry and observed tracks."""
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import sys
from xml.parsers.expat import ParserCreate
import numpy as np
import orjson
from sklearn.ensemble import HistGradientBoostingClassifier
from scripts import systems_division_renewal as base

HOME=base.BASE/"2026-12-19-systems-division-trajectories"
PROJECTION=base.BASE/"2026-12-17-division-trajectory-inputs/paths.py"
PROJECT="05d95c18e197e4954615f84ee2a511ccbc95b92597ae6b0fb2fe9dd0c5222cf9"
PRIOR="41cd4157115fe76c1b6f0a2b4f40d09d624c81273079c850b610f7f5185d8f76"
SOURCES={
    "stage_no_lineage":("division-phase","040f23df93a008a7a2807e0dbd34f90bb4228a0ede04458af8eabde46b0410a8"),
    "vector_raw":("live-vectors",base.LEDGER),
    "blend_local":("division-pooling","b499bb6ba3870de3d63172440f46b3c0988000b762d5cd3e1cddf4936afddb70"),
    "rank_legacy":("division-conditional","cce0bbfd723e77247fbcfb8407b2edabf1502da571971c9aa58a6bf1a7338efd")}
NAMES=("pose_consensus","pose_trees","pose_plain","pose_static","pose_direct","pose_exchange","pose_pulse")
require=base.require


def freeze(pin):
    require(__debug__,"Use Python checks")
    for rel,sha in base.manifest(HOME/"frozen.sha256",pin).items():
        saved=base.checked(HOME/rel,sha)
        target="tests" if saved.name.startswith("test_") else ("docs" if saved.suffix==".md" else "scripts")
        base.checked(Path(target)/saved.name,sha)
    base.checked(PROJECTION,PROJECT)
    base.checked(base.HOME/"SHA256SUMS",PRIOR)


def ellipse(row):
    """Use only the current outline fit. Pixel intensity can encode track identity."""
    area=float(row["AREA"])
    ratio=float(row["ELLIPSE_ASPECTRATIO"])
    angle=2*float(row["ELLIPSE_THETA"])
    scale=np.sqrt(area)
    return (int(row["FRAME"]),int(row["ID"]),float(row["POSITION_X"]),float(row["POSITION_Y"]),
            area,ratio,float(row["ELLIPSE_X0"])/scale,float(row["ELLIPSE_Y0"])/scale,
            np.log(ratio)*np.cos(angle),np.log(ratio)*np.sin(angle),
            float(row["CIRCULARITY"]),float(row["SOLIDITY"]))


def clemson(path):
    obs,edges=[],[]
    def collect(tag,row):
        if tag=="Spot" and int(row["FRAME"])<=280:
            size=np.array([row["AREA"],row["ELLIPSE_ASPECTRATIO"]],float)
            if np.isfinite(size).all() and size.min()>0:
                obs.append(ellipse(row))
        elif tag=="Edge":
            edges.append((int(row["SPOT_SOURCE_ID"]),int(row["SPOT_TARGET_ID"])))
    parser=ParserCreate()
    parser.StartElementHandler=collect
    with path.open("rb") as stream:
        parser.ParseFile(stream)
    return obs,edges


def box(row):
    x,y=row["centroid"]
    bx,by,w,h=row["bbox"]
    area=row["area"]
    scale=1024/np.sqrt(area)
    return (1024*x,1024*y,area,max(w,h)/min(w,h),
            (bx-x)*scale,(by-y)*scale,np.log(w/h),0.)


def granada(path):
    # Reuse the locked byte projection that discards future fields before decoding.
    spec=importlib.util.spec_from_file_location("projected",base.checked(PROJECTION,PROJECT))
    projected=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(projected)
    videos=defaultdict(list)
    frames=defaultdict(dict)
    with path.open("rb") as stream:
        header=stream.read(12_000_000)
        delim=b', "annotations": ['
        offset=header.index(delim)
        for image in orjson.loads(header[:offset]+b'}')["images"]:
            frames[image["video_id"]][image["frame_id"]]=image["id"]
        origins={v:min(d) for v,d in frames.items()}
        stream.seek(offset+len(delim))
        for row in projected.project(stream):
            v=row["video_id"]
            t=row["time_step"]-origins[v]
            if t>140 or row["category_id"]!=1 or min(*row["bbox"][2:],row["area"])<=0:
                continue
            require(frames[v][row["time_step"]]==row["image_id"],"Frame registration")
            videos[v].append((t,row["id"],row["cell_id"],row["parent_label"],*box(row)))
    for v in sorted(videos):
        seen,lookup,obs,edges=set(),{},[],[]
        for t,key,cell,parent,*vals in sorted(videos.pop(v)):
            require((t,cell) not in lookup,"Duplicate track")
            prev=lookup.get((t-1,cell))
            if prev is None and cell not in seen and parent is not None:
                prev=lookup.get((t-1,parent))
            if prev is not None:
                edges.append((prev,key))
            lookup[t,cell]=key
            seen.add(cell)
            obs.append((t,key,*vals))
        yield v,obs,edges


def history(obs,edges,rate,keys,hours):
    """Only incoming links, unique across the two frames connected by a link."""
    by_key={row[1]:k for k,row in enumerate(obs)}
    require(len(by_key)==len(obs),"Duplicate spot")
    frames=np.array([row[0] for row in obs])
    links=set()
    for a,b in edges:
        if a not in by_key or b not in by_key:
            continue
        i,j=by_key[a],by_key[b]
        if frames[i]>frames[j]:
            i,j=j,i
        if frames[j]==frames[i]+1:
            links.add((i,j))
    pred=np.full(len(frames),-1)
    if links:
        src,dest=np.array(list(links)).T
        use=(np.bincount(src)[src]==1)&(np.bincount(dest)[dest]==1)
        pred[dest[use]]=src[use]
    cursor=np.array([by_key[k] for k in keys],int)
    np.testing.assert_array_equal(frames[cursor],np.asarray(hours)*rate)
    paths=[cursor]
    for _ in range(2*rate):
        cursor=pred[cursor]
        require(np.all(cursor>=0),"Missing unique contiguous predecessor")
        paths.append(cursor)
    raw=np.array([row[2:] for row in obs],float)
    return raw[np.column_stack(paths[::rate//2])]


def features(seq,hour):
    """Separate the at-issue shape from its recent history and co-motion."""
    size=seq[:,:,2]
    pose=seq[:,:,4:]
    vectors=pose.reshape(len(seq),5,-1,2)[:,:,:2]
    lengths=np.linalg.norm(vectors,axis=-1)
    state=np.concatenate([pose,lengths],axis=2)
    now=state[:,0]
    _,idx,count=np.unique(hour,return_inverse=True,return_counts=True)
    means=np.column_stack([np.bincount(idx,weights=col)/count for col in now.T])
    static=np.c_[now,now-means[idx]]
    old=state[:,1:]
    deltas=vectors[:,:-1]-vectors[:,1:]
    turns=np.linalg.norm(deltas,axis=-1)
    steps=(seq[:,:-1,:2]-seq[:,1:,:2])/np.sqrt(size[:,:-1,None])
    offset=pose[:,:,:2]*np.sqrt(size[:,:,None])
    center=seq[:,:,:2]+offset
    center_speed=np.linalg.norm(center[:,:-1]-center[:,1:],axis=-1)/np.sqrt(size[:,:-1])
    direction=steps/np.sqrt(.0025+(steps**2).sum(-1,keepdims=True))
    dx,dy=direction.transpose(2,0,1)
    # Projection onto the displacement and its unsigned double-angle axis.
    radial=(direction*pose[:,:-1,:2]).sum(-1)
    alignment=(dx**2-dy**2)*pose[:,:-1,2]+2*dx*dy*pose[:,:-1,3]
    motion=np.concatenate([turns,center_speed[:,:,None],radial[:,:,None],alignment[:,:,None]],axis=2)
    dynamic=np.c_[now-old[:,0],now-old.mean(1),old.std(1),
                  motion[:,0],motion.mean(1),motion.max(1)]
    return static,dynamic


def inputs(site):
    source=json.loads(base.previous("inputs.json").read_text())["panels"]["history_"+site]["inputs"]
    paths={Path(rel).name:base.checked(base.BASE/rel,sha) for rel,sha in source.items()}
    pilot,query=(base.load(paths[name+".npz"]) for name in ("pilot","query"))
    require(set(pilot)=={"field","key","x","lag"} and set(query)=={"field","key","x"},"Input schema")
    rate=2 if site=="Granada" else 4
    lag=pilot["lag"]
    base.states(lag,rate,"renewal")
    require(pilot["x"][:,0].min()==2 and pilot["x"][:,0].max()==46,"Incomplete pilot")
    require(set(query["x"][:,0])==set(range(48,72,2)),"Wrong query clock")
    require((len(query["field"]),len(np.unique(query["field"])))==base.SITES[site],"Query size")
    x,field,keys=(np.concatenate([pilot[k],query[k]]) for k in ("x","field","key"))
    if rate==2:
        groups=granada(paths["transient.json"])
    else:
        groups=((k,*clemson(paths[f"mdamb_FLD_{k}.xml"])) for k in np.unique(field))
    fixed=dynamic=None
    covered=np.zeros(len(x),bool)
    prefix=0
    for v,obs,edges in groups:
        rows=np.flatnonzero(field==v)
        require(len(rows)>0 and not covered[rows].any(),"Unexpected recording")
        clock=x[rows,0]
        seq=history(obs,edges,rate,keys[rows],clock)
        shape=np.log(seq[:,:,2:4])
        np.testing.assert_allclose(np.c_[shape[:,0],shape[:,0]-shape[:,1],shape[:,0]-shape[:,-1]],
                                   x[rows,15:21],rtol=1.e-6,atol=1.e-6)
        np.testing.assert_allclose(np.linalg.norm(seq[:,0,:2]-seq[:,1,:2],axis=1)
                                   /np.exp((x[rows,15]-x[rows,13])*.5),x[rows,23],
                                   rtol=2.e-6,atol=1.e-6)
        current,change=features(seq,clock)
        if fixed is None:
            fixed=np.empty((len(x),current.shape[1]),np.float32)
            dynamic=np.empty((len(x),change.shape[1]),np.float32)
        fixed[rows],dynamic[rows]=current,change
        covered[rows]=True
        # Independently trim all annotations and links after the first held issue.
        keep=clock<=48
        if keep.any():
            short=history([r for r in obs if r[0]<=48*rate],edges,rate,keys[rows][keep],clock[keep])
            np.testing.assert_array_equal(short,seq[keep])
            for new,whole in zip(features(short,clock[keep]),[current,change],strict=True):
                np.testing.assert_array_equal(new,whole[keep])
            prefix+=int(keep.sum())
    require(covered.all() and np.isfinite(fixed).all() and np.isfinite(dynamic).all(),"Missing geometry")
    refs=[]
    for name,(stem,pin) in SOURCES.items():
        d=base.BASE/("2026-12-17-"+stem)
        item="history_"+site+".npz"
        q=base.load(base.checked(d/item,base.manifest(d/"SHA256SUMS",pin)[item]))
        for key,j in [("field",query["field"]),("key",query["key"]),("hour",query["x"][:,0])]:
            np.testing.assert_array_equal(q[key],j)
        refs.append(q["prob"][:,q["names"].tolist().index(name)])
    return x,query,lag,rate,fixed,dynamic,np.column_stack(refs),prefix


def combine(early,late):
    return early+(1-early)*late


def exchange(field,hour):
    order=np.lexsort((hour,field))
    split=np.r_[True,(np.diff(field[order])!=0)|(np.diff(hour[order])!=0)]
    roll=np.roll(order,1)
    start=np.flatnonzero(split)
    roll[start]=order[np.r_[start[1:],len(order)]-1]
    result=np.empty_like(order)
    result[order]=roll
    return result


def fit(x,field,hour,lag,rate,fixed,pulse,refs):
    n=len(lag)
    require(len(x)==n+len(field),"Query alignment")
    original=x[:,1:].astype(np.float32)
    full=np.column_stack([original,fixed,pulse])
    def learn(inputs,target):
        model=HistGradientBoostingClassifier(learning_rate=.085,max_iter=75,max_leaf_nodes=15,
            min_samples_leaf=40,l2_regularization=1.5,max_bins=63,random_state=884,early_stopping=False)
        model.fit(inputs,target)
        return model
    first=(lag>0)&(lag<=rate//2)
    def hazards(inputs,control=False):
        train=learn(inputs[:n],first)
        later=learn(inputs[:n][~first],lag[~first]>0)
        q=inputs[n:]
        if control:
            displaced=q.copy()
            displaced[:,original.shape[1]:]=q[exchange(field,hour),original.shape[1]:]
            q=np.vstack((q,displaced))
        return combine(train.predict_proba(q)[:,1],later.predict_proba(q)[:,1])
    reference=refs.mean(1)
    plain=hazards(original)
    static=hazards(np.c_[original,fixed])
    direct=learn(full[:n],lag>0).predict_proba(full[n:])[:,1]
    intact,moved=np.split(hazards(full,True),2)
    return np.column_stack([reference,intact,*[(reference+p)/2 for p in (plain,static,direct,moved,intact)]])


def issue(pin):
    freeze(pin)
    folder=HOME/"issued"
    folder.mkdir()
    details={}
    for site in base.SITES:
        print("Reconstruct",site,flush=True)
        x,query,lag,rate,fixed,pulse,refs,prefix=inputs(site)
        print("Training",site,len(lag),fixed.shape,pulse.shape,flush=True)
        f,h=query["field"],query["x"][:,0]
        pred=fit(x,f,h,lag,rate,fixed,pulse,refs)
        require(np.isfinite(pred).all() and pred.min()>=0 and pred.max()<=1,"Invalid probability")
        file=folder/(site+".npz")
        np.savez_compressed(file,field=f,hour=h,key=query["key"],pred=pred,names=NAMES,refs=refs)
        details[site]=dict(file=base.digest(file),pilot=len(lag),events=int((lag>0).sum()),
            early=int(((lag>0)&(lag<=rate//2)).sum()),query=len(pred),truncated_rows=prefix,
            columns=[fixed.shape[1],pulse.shape[1]])
        print("Issued",site,details[site],flush=True)
        del x,query,lag,fixed,pulse,refs
    freeze(pin)
    receipt=folder/"issued.json"
    with receipt.open("x") as stream:
        print(json.dumps(dict(study=884,lock=pin,source=base.LEDGER,sites=details),indent=2),file=stream)
    print("Release",base.digest(receipt),flush=True)


if __name__=="__main__":
    issue(*sys.argv[1:])
