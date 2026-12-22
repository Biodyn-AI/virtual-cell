"""Study 844. Read-only independent recomputation using NumPy and standard Python.

Run via python -m scripts.systems_polysome_crosscheck with positional arguments
GROUP RAWROOT FORECASTROOT OUTPUT LOCK_PATH LOCK_SHA ACQUISITION_SHA FORECAST_SHA SCORES_SHA.
Use absolute paths to the three parent directories above the group, and an absolute
lock path. The only output is a JSON verification summary on standard output.
"""
from hashlib import file_digest, sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[1]
ATLAS = Path('/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses/2026-12-18-systems-atlas/issued/metadata.npz')
ATLAS_PIN = '28777b64dd5454773ccc3651b1fc44b2f63d4731ed3c008c032c06678e598264'
NOMINEE = 'fraction_calibration'
PRIOR = """zero input half_input attenuated ridge direct_tree input_residual without_atlas
attenuated_residual local_curve pooled_curve ols lad proxy_ridge proxy_mean proxy_median
program_adjusted program_raw program_transport program_ridge program_mean program_median
no_programs no_networks no_profiles permuted_programs direct_program index_slope
coupled_count coupling_off coupling_one coupled_raw coupled_no_programs within_index""".split()
SITES = dict(stress=dict(NCI=5,Indiana=3),candidate=dict(Tohoku=2,Curitiba=3,CuritibaO=3),curie=dict(Curie=3))
LEAD = ('all','separate','matched')
SIZES = (16384,65536)
READERS = dict(candidate='4c6036358ad2dd415a15d5112f47446ef362fa79671729e3d56eada78f66c73d',
               secondary='f4ac1b025b2329c2d5618662c4b5112882d6ba80072b91e5f49461f6e54b3bf7')


def require(ok,where):
    if not ok:
        raise ValueError('Study 844 mismatch in '+where)


def sha(path):
    require(path.is_file() and path.resolve()==path,'source path')
    with path.open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()


def document(path,pin):
    def unique(pairs):
        values = dict(pairs)
        require(len(values)==len(pairs),'duplicate JSON key')
        return values
    require(sha(path)==pin,path.name+' digest')
    with path.open() as stream:
        return json.load(stream,object_pairs_hook=unique)


def close(x,y,key):
    require(np.shape(x)==np.shape(y) and np.allclose(x,y,rtol=2e-11,atol=2e-11),key)


def compare(actual,expected,key):
    if isinstance(expected,dict):
        require(isinstance(actual,dict) and set(actual)==set(expected),key+' keys')
        for k,v in expected.items():
            compare(actual[k],v,key+'/'+k)
    elif isinstance(expected,float):
        require(isinstance(actual,(float,np.floating)) and np.isfinite(actual) and
                abs(actual-expected)<=2e-11*(1+abs(expected)),key)
    else:
        require(type(actual) is type(expected) and actual==expected,key)


def roster(labels):
    require(35<=len(labels)<=46 and labels[:34]==PRIOR and NOMINEE in labels
            and all(name.isidentifier() for name in labels) and len(labels)==len(set(labels))
            and set(labels).isdisjoint((*LEAD,'singles','prior837','reference')),'label registration')
    names = labels.copy()
    spec = [(i,i,4) for i in range(len(labels))]
    for a,b in combinations(range(len(labels)),2):
        for weight in range(1,4):
            names.append(f'{25*weight}%:{labels[a]}+{labels[b]}')
            spec.append((a,b,weight))
    nom = labels.index(NOMINEE)
    ids = [i for i in range(len(names)) if i!=nom]
    fields = dict(all=ids,separate=[i for i in ids if nom not in spec[i][:2]],
                  matched=[i for i in ids if min(spec[i][:2])>=9],
                  singles=[i for i in ids if i<len(labels)],
                  prior837=[i for i in ids if max(spec[i][:2])<34])
    fields.update({labels[i]:[i] for i in fields['singles']})
    fields['reference'] = [len(names)]
    return names+['reference'],spec,fields


def folds(chrom):
    names,n = np.unique(chrom,return_counts=True)
    require(len(names)>=4,'chromosomes')
    load = [0]*4
    assignment = np.empty(len(chrom),int)
    for count,name in sorted(zip(n,names),key=lambda x:(-x[0],x[1])):
        fold = load.index(min(load))
        assignment[chrom==name] = fold
        load[fold] += count
    return assignment


def change(values,groups,q):
    """Normalize each condition and index separately using only positive training counts."""
    out = np.zeros((len(values),values.shape[-1]))
    for fold in range(4):
        hold = groups==fold
        for arm,sign in enumerate((-1,1)):
            for k,counts in enumerate(values[:,arm].T):
                train = counts[(counts>0)&~hold]
                require(len(train),'empty training library')
                out[hold,k] += sign*np.log2(1+counts[hold]/(q*np.median(train)))
    return out


def complement(reference):
    return np.stack([np.delete(reference,k,axis=1).mean(1) for k in range(reference.shape[1])],axis=1)


def statistics(p,y,ref,chrom,spec):
    """Order genes once, then reduce each rotation's mixture columns in short blocks."""
    order = np.argsort(chrom,kind='stable')
    names,starts,n = np.unique(chrom[order],return_index=True,return_counts=True)
    totals = np.empty((y.shape[1],len(n),len(spec)+1))
    for k in range(len(totals)):
        target = y[order,k]
        forecast = p[order,k].T.copy()
        for start in range(0,len(spec),48):
            i,j,w = np.asarray(spec[start:start+48]).T
            mixed = (forecast[i]*w[:,None]+forecast[j]*(4-w[:,None]))/4
            absolute = np.abs(mixed-target)
            totals[k,:,start:start+len(i)] = np.add.reduceat(absolute,starts,axis=1).T
        totals[k,:,-1] = np.add.reduceat(abs(ref[order,k]-target),starts)
    return list(map(str,names)),n,totals


def best_costs(sums,fields,counts,size,nom):
    """Drop only strictly worse columns in each field. Never drop an exact tie."""
    active = {}
    keep = {nom}
    for key,ids in fields.items():
        subset = np.asarray(ids)
        if len(ids)>20:
            sample = sums[:,subset]
            for i in np.argsort(sample.sum(0))[:6]:
                subset = subset[~np.all(sums[:,subset]>sample[:,i:i+1]+1.e-10,axis=0)]
        active[key] = subset
        keep.update(subset)
    choices = np.array(sorted(keep))
    reduced = sums[:,choices]
    active = {k:np.searchsorted(choices,v) for k,v in active.items()}
    draws = np.random.default_rng(841).multinomial(len(counts),np.ones(len(counts))/len(counts),size=size)
    cost = {k:np.empty(size) for k in [*fields,NOMINEE]}
    for start in range(0,size,512):
        batch = slice(start,start+512)
        weights = draws[batch]
        loss = weights@reduced
        loss /= (weights@counts)[:,None]
        cost[NOMINEE][batch] = loss[:,np.searchsorted(choices,nom)]
        for key,idx in active.items():
            cost[key][batch] = loss[:,idx].min(1)
    return cost


def gains(own,rival):
    with np.errstate(divide='ignore',invalid='ignore'):
        values = 100*(1-own/rival)
    return np.where(rival==0,np.nan,values)


def finite(v):
    return float(v) if np.isfinite(v) else None


def limits(x):
    return tuple(map(finite,np.percentile(x,[.625,99.375])))


def contrasts(names,fields,nom,order,n,sums,documented,size):
    cost = best_costs(sums,fields,n,size,nom)
    # Verify losses independently. Resolve exact tie ordering on the already-verified
    # stored statistics to avoid tiny differences in the reduction order.
    weight = np.ones((len(n)+1,len(n)))
    np.fill_diagonal(weight[1:],0.)
    point = (weight@sums)/(weight@n)[:,None]
    submitted = (weight@documented)/(weight@n)[:,None]
    own = point[:,nom]
    report = {}
    for key,idx in fields.items():
        winners = np.asarray(idx)[submitted[:,idx].argmin(1)]
        rival = point[:,idx].min(1)
        close(rival,point[np.arange(len(n)+1),winners],key+' winner costs')
        labels = [names[i] for i in winners]
        gain = gains(own,rival)
        low,high = limits(gains(cost[NOMINEE],cost[key]))
        absolute = rival-own
        lo,hi = limits(cost[key]-cost[NOMINEE])
        report[key] = dict(best=labels[0],mae=float(own[0]),rival_mae=float(rival[0]),
                           gain=finite(gain[0]),rivals=len(idx),draws=size,lower=low,upper=high,
                           absolute_gain=float(absolute[0]),absolute_lower=lo,absolute_upper=hi,
                           omissions=dict(zip(order,map(finite,gain[1:]),strict=True)),
                           absolute_omissions=dict(zip(order,map(float,absolute[1:]),strict=True)),
                           omission_winners=dict(zip(order,labels[1:],strict=True)),
                           undefined_draws=int(np.count_nonzero(cost[key]==0)),
                           pass_site=bool(low is not None and low>0 and np.all(gain>0)))
    return report


def verify_panel(saved,labels,p,raw,chrom,q,sizes=SIZES):
    require(set(saved)=={'genes','rotations','chromosomes','chromosome_sizes','mae','rotation_sums',
                         'absolute_error_sums','runs','comparisons'},'panel record fields')
    names,spec,fields = roster(labels)
    nom = labels.index(NOMINEE)
    ref = change(raw[:,:,1],folds(chrom),q)
    y = complement(ref)
    order,n,totals = statistics(p,y,ref,chrom,spec)
    sums = totals.mean(0)
    require(saved['genes']==len(y) and saved['rotations']==y.shape[1] and saved['chromosomes']==order
            and saved['chromosome_sizes']==n.tolist(),'site dimensions')
    close(saved['rotation_sums'],totals,'rotation losses')
    documented = np.asarray(saved['absolute_error_sums'])
    close(documented,sums,'chromosome sums')
    compare(saved['mae'],dict(zip(names,(sums.sum(0)/len(y)).tolist(),strict=True)),'MAE')
    schedule = sizes[:1]
    point = sums.sum(0)
    if any(point[nom]<min(point[fields[k]]) for k in ('all','separate')):
        schedule = sizes
    require(set(saved['runs'])=={str(k) for k in schedule},'draw schedule')
    cumulative = dict.fromkeys(fields,True)
    for size in schedule:
        report = contrasts(names,fields,nom,order,n,sums,documented,size)
        compare(saved['runs'][str(size)],report,str(size))
        for key in fields:
            cumulative[key] &= report[key]['pass_site']
    for key in fields:
        report[key]['pass_site'] = cumulative[key]
    compare(saved['comparisons'],report,'combined decisions')
    return all(cumulative[k] for k in LEAD)


def panel_keys(group):
    return {f'{s}_polysome_{q}' for s in SITES[group] for q in (.1,1.)}


def decisions(group,passes):
    sites = SITES[group]
    require(set(passes)==panel_keys(group),'panels')
    def pair(q):
        if group!='curie':
            return all(passes[f'{s}_polysome_{q}'] for s in sites if s!='CuritibaO')
    return dict(primary=pair(.1),sensitivity=pair(1.))


def canonical(note):
    return sha256((json.dumps(note,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()).hexdigest()


def registration(group,path,pin):
    lock = document(path,pin)
    required = dict(assessment='scripts/systems_polysome_evaluation.py',
                    forecast='scripts/systems_polysome_forecast.py',
                    release='scripts/systems_polysome_release.py',
                    plans='docs/repeat_systems_polysome_evaluation_plan.md')
    require(set(lock)=={'study',*required,*READERS} and lock['study']==838,'lock')
    for key,name in required.items():
        require(name in lock[key],key+' inventory')
    for key,digest in READERS.items():
        if key=='secondary' and group=='candidate' and lock[key] is None:
            continue
        require(canonical(lock[key])==digest,key+' program')
    for field in [*required,*READERS]:
        for name,digest in (lock[field] or {}).items():
            file = REPO/name
            require(file.is_relative_to(REPO) and file.relative_to(REPO).as_posix()==name
                    and sha(file)==digest,'locked '+name)
    if group=='candidate':
        name = 'results/systems_polysome_candidate_issued.json'
        return document(REPO/name,lock['candidate'][name])['sites']
    name = 'results/systems_polysome_complete_issued.json'
    return document(REPO/name,lock['secondary'][name])['files']


def sources(group,pin,metadata,records):
    require(set(records)==set(SITES[group])-{'CuritibaO'},'physical sources')
    for site,entry in records.items():
        origin = {k:metadata[site][k] for k in ('url','modified','size','header_sha256','series','project')}
        require(len(entry['sha256'])==64 and all(c in '0123456789abcdef' for c in entry['sha256']),'source digest')
        expected = dict(study=838,group=group,lock=pin,source=site,synthetic=False,origin=origin,
                        etag=metadata[site].get('etag'),sha256=entry['sha256'])
        require(entry==dict(expected,receipt=canonical(expected)),site+' source')


def packet(path,pin,fields):
    require(sha(path)==pin,path.name+' digest')
    with np.load(path,allow_pickle=False) as arrays:
        require(sorted(arrays.files)==sorted(fields),path.name+' keys')
        return tuple(arrays[k] for k in fields)


def counts(values,shape):
    require(values.shape==shape and values.dtype==np.float64 and np.isfinite(values).all()
            and values.min()>=0 and values.max()<2**53 and np.equal(values,np.floor(values)).all(),
            'library counts')


def load_members(group,root,predictions,released,issued):
    sites = SITES[group]
    members = {site+'.npz' for site in sites}
    require(set(released['visible'])==members==set(released['private']) and set(issued['axis'])==set(sites)
            and set(issued['files'])=={f'{s}_polysome_{q}.npy' for s in sites for q in (.1,1.)},
            'member inventory')
    require(sha(ATLAS)==ATLAS_PIN,'atlas hash')
    with np.load(ATLAS,allow_pickle=False) as archive:
        atlas = archive['chromosome']
    require(atlas.shape==(19301,),'atlas dimensions')
    views,p = {},{}
    axis = None
    for site,r in sites.items():
        key = site+'.npz'
        indices,v = packet(root/'visible'/key,released['visible'][key],('axis','visible'))
        require(indices.ndim==1 and indices.dtype==np.int64 and len(indices)>=10000
                and 0<=indices[0] and indices[-1]<len(atlas) and np.all(np.diff(indices)>0)
                and sha256(indices.astype('<i8').tobytes()).hexdigest()==issued['axis'][site]
                and (axis is None or np.array_equal(indices,axis)),site+' gene indices')
        axis = indices
        chrom = atlas[axis]
        require(len(np.unique(chrom))>=20,'chromosome coverage')
        counts(v,(r,len(axis),3))
        views[site] = v
        for q in (.1,1.):
            key = f'{site}_polysome_{q}.npy'
            path = predictions/key
            require(sha(path)==issued['files'][key],key+' hash')
            x = np.load(path,mmap_mode='r',allow_pickle=False)
            require(x.shape==(len(axis),r,len(issued['labels'])) and x.dtype==np.float64
                    and np.isfinite(x).all() and not x[:,:,0].any(),key+' dtype, shape, zero')
            direct = change(v[:,:,(0,2)].transpose(1,2,0),folds(chrom),q)
            require(np.allclose(x[:,:,1],direct,rtol=0.,atol=2e-13)
                    and np.allclose(x[:,:,2],.5*direct,rtol=0.,atol=2e-13),key+' visible baselines')
            p[site,q] = x
    # Open protected members only after ALL visible inputs and predictions passed.
    raw = {}
    for site,r in sites.items():
        key = site+'.npz'
        common,x = packet(root/'private'/key,released['private'][key],('common','raw'))
        counts(x,(len(axis),2,2,r))
        require(common.dtype==np.int64 and np.array_equal(common,axis)
                and np.array_equal(views[site],np.stack((x[:,0,0].T,x[:,0,1].T,x[:,1,0].T),axis=2)),
                site+' visible controls or inputs')
        raw[site] = x
    if group=='candidate':
        require(np.array_equal(raw['Curitiba'][:,0],raw['CuritibaO'][:,0]),'shared controls')
    return raw,p,chrom


def audit(group,rawroot,forecastroot,output,lockpath,lockpin,acquisition,forecast,scores):
    require(group in SITES,'group')
    root,predictions,destination = [Path(path)/group for path in (rawroot,forecastroot,output)]
    metadata = registration(group,Path(lockpath),lockpin)
    released = document(root/'issued.json',acquisition)
    issued = document(predictions/'issued.json',forecast)
    require(released['study']==838 and issued['study']==840 and issued['acquisition']==acquisition
            and issued['nominee']==NOMINEE and all(note['lock']==lockpin and note['group']==group
            and note['synthetic'] is False for note in (released,issued)),'receipt chain')
    sources(group,lockpin,metadata,released['sources'])
    labels = issued['labels']
    names,_,fields = roster(labels)
    report = document(destination/'scores.json',scores)
    identity = dict(study=841,group=group,lock=lockpin,acquisition=acquisition,forecasts=forecast,
                    nominee=NOMINEE,labels=labels,names=names,fields=fields,seed=841)
    require(set(report)=={*identity,'panels','decisions'} and all(report[k]==v for k,v in identity.items()),
            'score identity or roster')
    require(set(report['panels'])==panel_keys(group),'score panels')
    raw,p,chrom = load_members(group,root,predictions,released,issued)
    passes = {}
    for (site,q),values in p.items():
        key = f'{site}_polysome_{q}'
        passes[key] = verify_panel(report['panels'][key],labels,values,raw[site],chrom,q)
    pair = decisions(group,passes)
    compare(report['decisions'],pair,'paired decisions')
    for folder,files in ((predictions,issued['files']),(root/'visible',released['visible']),
                         (root/'private',released['private'])):
        require(all(sha(folder/k)==v for k,v in files.items()),'file changed during verification')
    for path,pin in ((Path(lockpath),lockpin),(root/'issued.json',acquisition),
                     (predictions/'issued.json',forecast),(destination/'scores.json',scores)):
        require(sha(path)==pin,'receipt changed during verification')
    return dict(study=844,group=group,lock=lockpin,acquisition=acquisition,forecasts=forecast,scores=scores,
                individuals=len(labels),entries=len(names)-1,genes=len(chrom),chromosomes=len(set(chrom)),
                runs={k:list(map(int,v['runs'])) for k,v in report['panels'].items()},
                passed=passes,decisions=pair,verified=True)


if __name__=='__main__':
    print(json.dumps(audit(*sys.argv[1:]),sort_keys=True,indent=2,allow_nan=False))
