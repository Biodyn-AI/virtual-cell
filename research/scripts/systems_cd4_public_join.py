"""Join study 895 forecasts, independently recomputing all rank projections."""
import sys
import time
import numpy as np
from scripts import systems_cd4_public as p
from scripts.systems_protein_cd8_inputs import check,checked,read,sha,write


def transforms(raw,ends,y):
    check(raw.shape==(ends[-1],2) and len(ends)==len(y) and np.isfinite(raw).all()
          and np.min(np.diff(np.r_[0,ends]))>0,'Invalid row blocks')
    rows=[]
    for block,ref in zip(np.split(raw,ends[:-1]),y,strict=True):
        rows.append(np.column_stack([p.inputs.public_variants(v,ref) for v in block.T]))
    return np.vstack(rows)


def review(legacy,x,y,q,ends,raw,pred):
    # Recreate study 889 inputs and rank postprocessing using study 366 primitives.
    # Its historical "centered" shortcut clipped predictions. Here, as in 889,
    # centering and feasibility projection apply directly without clipping.
    a,b,c=p.matrices(x,y,q)
    z=[legacy.features(dict(x=t,query=v)) for t,v in zip(x,q,strict=True)]
    np.testing.assert_array_equal(a,np.vstack([r[:128] for r in z]))
    np.testing.assert_array_equal(b,np.concatenate([legacy.mid(t) for t in y]))
    np.testing.assert_array_equal(c,np.vstack([r[128:] for r in z]))
    worst=0.
    for ref,block,out in zip(y,np.split(raw,ends[:-1]),np.split(pred,ends[:-1]),strict=True):
        n=len(block)
        centered=block-block.mean(0)+.5
        adjusted=.5+(centered-.5)*(128/127)*((n-1)/n)
        # 366's helper accepts six targets. Repeat the one reference vector.
        knots=legacy.tied_ranks(np.tile(ref[:,None],(1,6)),n)[:,:2]
        tied=legacy.project(adjusted,knots)
        alt=legacy.project(np.column_stack([centered,adjusted,tied]))[:,[0,2,4,1,3,5]]
        np.testing.assert_allclose(alt,out,atol=5.e-12,rtol=0.)
        worst=max(worst,float(np.max(np.abs(alt-out))))
        check((np.sort(out,axis=0).cumsum(0)-(np.arange(1,n+1)**2/(2*n))[:,None]).min()>-2.e-10
              and abs(out.mean(0)-.5).max()<2.e-12,'Infeasible midrank estimates')
    return worst


def sources(site,lock,join,pins):
    check(site in p.SITES and len(pins)==2,'Missing or unknown source')
    p.authenticate('program.json',lock)
    p.authenticate('join.json',join)
    x,y,q,ids,ends,_,ref=p.inputs.cohort(site)
    parts=[]
    for kind,pin in zip(p.MODELS,pins,strict=True):
        src=p.ROOT/'estimates'/(site+'_'+kind)
        info=read(src.with_suffix('.json'),pin)
        identity=dict(study=895,site=site,engine=kind,lock=lock,source=p.inputs.PIN,
                      marker=p.inputs.INPUT,ensembles=8)
        check(all(info[k]==v for k,v in identity.items()),'Source metadata mismatch')
        with np.load(checked(src.with_suffix('.npz'),info['file'])) as f:
            check(set(f.files)=={'raw','ids','ends','reference_ids'},'Unexpected raw file')
            for key,expected in [('ids',ids),('ends',ends),('reference_ids',ref)]:
                np.testing.assert_array_equal(f[key],expected)
            v=f['raw']
            check(v.dtype==np.float64 and v.shape==(len(ids),),'Raw forecast shape or precision')
            parts.append(v)
    return x,y,q,ids,ends,np.column_stack(parts)


def site(name,lock,join,pins):
    x,y,q,ids,ends,raw=sources(name,lock,join,pins)
    pred=transforms(raw,ends,y)
    error=review(p.controls(),x,y,q,ends,raw,pred)
    out=p.ROOT/'predictions'/name
    path=out.with_suffix('.npz')
    with path.open('xb') as f:
        np.savez(f,ids=ids,ends=ends,raw=raw,pred=pred)
    record=dict(study=895,site=name,lock=lock,join=join,methods=p.METHODS,people=len(y),queries=len(ids),
                source_receipts=dict(zip(p.MODELS,pins,strict=True)),file=sha(path),
                maximum_projection_error=error,completed=time.time())
    return write(out.with_suffix('.json'),record)


def validate(name,lock,join,pin):
    check(name in p.SITES,'Unauthorized site')
    src=p.ROOT/'predictions'/name
    note=read(src.with_suffix('.json'),pin)
    check(note['study']==895 and note['site']==name and note['methods']==p.METHODS
          and note['lock']==lock and note['join']==join,'Bad site receipt')
    path=checked(src.with_suffix('.npz'),note['file'])
    pins=[note['source_receipts'][k] for k in p.MODELS]
    x,y,q,ids,ends,raw=sources(name,lock,join,pins)
    check(note['queries']==len(ids) and note['people']==len(y),'Counts changed')
    with np.load(path) as f:
        check(set(f.files)=={'ids','ends','raw','pred'},'Unexpected final columns')
        for k,expected in [('ids',ids),('ends',ends),('raw',raw),('pred',transforms(raw,ends,y))]:
            check(f[k].dtype==expected.dtype,'Array type changed')
            np.testing.assert_array_equal(f[k],expected)
        check(review(p.controls(),x,y,q,ends,raw,f['pred'])==note['maximum_projection_error'],
              'Independent projection discrepancy')
    return note


def issue(lock,join,pins):
    check(len(pins)==len(p.SITES),'Require all six receipt pins')
    receipts=dict(zip(p.SITES,pins,strict=True))
    notes={k:validate(k,lock,join,pin) for k,pin in receipts.items()}
    check(sum(n['queries'] for n in notes.values())==107323 and sum(n['people'] for n in notes.values())==140,
          'Incomplete historical population')
    files={k+'.npz':n['file'] for k,n in notes.items()}
    joint=dict(study=895,lock=lock,join=join,methods=p.METHODS,sites=p.SITES,files=files,
               receipts=receipts,completed=time.time())
    return write(p.ROOT/'predictions'/'issued.json',joint)


if __name__=='__main__':
    mode,lock,join,*pins=sys.argv[1:]
    digest=issue(lock,join,pins) if mode=='join' else site(mode,lock,join,pins)
    print('Saved',mode,digest,flush=True)
