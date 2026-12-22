"""Study 841. Evaluate the locked external polysome forecasts separately by site."""
from pathlib import Path
import tempfile

import numpy as np

from scripts import systems_polysome_coupling as prior
from scripts import systems_polysome_extension as extension
from scripts import systems_polysome_release as release
from scripts.systems_serum_reader import REPO, require


PLAN='docs/repeat_systems_polysome_evaluation_plan.md'
PLAN_PIN='ce17ae4cbe69f3f6d5b20a6f341026e9b592a13af39a1452c6908016bd8955ce'
PROGRAM='scripts/systems_polysome_evaluation.py'
FORECAST='scripts/systems_polysome_forecast.py'
NOMINEE='fraction_calibration'
SITES={'stress':{'NCI':5,'Indiana':3},'candidate':{'Tohoku':2,'Curitiba':3,'CuritibaO':3},'curie':{'Curie':3}}
PRIMARY={'stress':('NCI','Indiana'),'candidate':('Tohoku','Curitiba'),'curie':()}
SCALES=(.1,1.)
LEAD=('all','separate','matched')
SEED=841
SIZES=(16384,65536)


def panels(group):
    return {f'{site}_polysome_{q}':(site,q) for site in SITES[group] for q in SCALES}


def roster(labels,nominee):
    require(isinstance(labels,list) and 34<=len(labels)<=46 and labels[:34]==prior.LABELS
            and all(isinstance(k,str) and k.isidentifier() for k in labels)
            and len(set(labels))==len(labels) and nominee==NOMINEE and nominee in labels
            and not set(labels).intersection((*LEAD,'singles','prior837','reference')),'Wrong forecast roster')
    names=prior.studies.roster(labels)
    spec=[(i,i,1.) for i in range(len(labels))]
    spec.extend((i,j,w) for i in range(len(labels)) for j in range(i+1,len(labels)) for w in (.25,.5,.75))
    require(len(names)==len(set(names))==len(spec),'Ambiguous mixtures')
    a,b=np.array([v[:2] for v in spec]).T
    j=labels.index(nominee)
    mask=np.arange(len(names))!=j
    groups=dict(all=mask,separate=(a!=j)&(b!=j),matched=a>=9,singles=a==b,prior837=b<34)
    fields={k:np.flatnonzero(mask&v) for k,v in groups.items()}
    for i,name in enumerate(labels):
        if i!=j:
            fields[name]=np.asarray([i])
    fields['reference']=np.asarray([len(names)])
    return names+['reference'],spec,fields


def outcomes(raw,groups,q):
    """Check all measured and held-index changes by independent positive medians."""
    targets,refs=extension.outcomes(raw,groups,q)
    reference=np.empty((len(raw),raw.shape[-1]))
    for fold in range(4):
        test=groups==fold
        for k in range(raw.shape[-1]):
            levels=[]
            for arm in (0,1):
                counts=raw[:,arm,1,k]
                median=np.median(counts[(~test)&(counts>0)])
                levels.append(np.log2(1+counts[test]/(q*median)))
            reference[test,k]=levels[1]-levels[0]
    target=np.column_stack([np.delete(reference,k,axis=1).mean(1) for k in range(raw.shape[-1])])
    np.testing.assert_allclose(reference,refs[...,0],rtol=0.,atol=2.e-13)
    np.testing.assert_allclose(target,targets[...,0],rtol=0.,atol=2.e-13)
    return targets[...,0],refs[...,0]


def totals(estimates,truth,reference,chromosome,spec):
    """Bounded gene batches. Construct mixtures before computing each rotation error."""
    order,group,counts=np.unique(chromosome,return_inverse=True,return_counts=True)
    require(len(order)>1,'Too few chromosome labels')
    left,right,weight=np.asarray(spec).T
    left,right=left.astype(int),right.astype(int)
    block=np.zeros((truth.shape[1],len(order),len(spec)+1))
    for j in range(len(order)):
        rows=np.flatnonzero(group==j)
        for start in range(0,len(rows),128):
            ids=rows[start:start+128]
            values=estimates[ids]
            mixed=weight*values[:,:,left]+(1-weight)*values[:,:,right]
            block[:,j,:-1]+=np.abs(mixed-truth[ids,:,None]).sum(0)
            block[:,j,-1]+=np.abs(reference[ids]-truth[ids]).sum(0)
    require(np.isfinite(block).all(),'Nonfinite error sums')
    return order,counts,block


def relative(own,rival):
    ratio=np.divide(own,rival,out=np.full_like(rival,np.nan),where=rival>0)
    return 100*(1-ratio)


def value(x):
    return float(x) if np.isfinite(x) else None


def contrasts(names,fields,nom,order,n,sums,draws):
    weights=np.random.default_rng(SEED).multinomial(len(n),np.full(len(n),1/len(n)),size=draws)
    # The first row is the full experiment, then single omissions, then paired draws.
    w=np.vstack((np.ones(len(n)),1-np.eye(len(n)),weights))
    costs=np.empty((len(w),len(fields)+1))
    winners={}
    for lo in range(0,len(w),384):
        block=w[lo:lo+384]
        losses=(block@sums)/(block@n)[:,None]
        costs[lo:lo+len(block),0]=losses[:,nom]
        for j,(key,ids) in enumerate(fields.items(),1):
            values=losses[:,ids]
            costs[lo:lo+len(block),j]=values.min(1)
            if lo==0:
                winners[key]=ids[values[:len(n)+1].argmin(1)]
    report={}
    own=costs[:,0]
    for j,(key,ids) in enumerate(fields.items(),1):
        rival=costs[:,j]
        delta=rival-own
        pct=relative(own,rival)
        low,high=np.quantile(pct[-draws:],[.00625,.99375])
        alo,ahi=np.quantile(delta[-draws:],[.00625,.99375])
        point,*omitted=winners[key]
        omitted_values=pct[1:len(n)+1]
        passed=low>0 and pct[0]>0 and np.all(omitted_values>0)
        report[key]=dict(best=names[point],rivals=len(ids),draws=draws,mae=own[0],rival_mae=rival[0],
                         gain=value(pct[0]),lower=value(low),upper=value(high),
                         absolute_gain=delta[0],absolute_lower=alo,absolute_upper=ahi,
                         omissions=dict(zip(order,map(value,omitted_values),strict=True)),
                         absolute_omissions=dict(zip(order,delta[1:len(n)+1],strict=True)),
                         omission_winners=dict(zip(order,[names[i] for i in omitted],strict=True)),
                         undefined_draws=int((rival[-draws:]==0).sum()),pass_site=bool(passed))
    return report


def assess(labels,estimates,truth,reference,chromosome,sizes=SIZES):
    names,spec,fields=roster(labels,NOMINEE)
    require(truth.ndim==2 and reference.shape==truth.shape and truth.shape[1] in (2,3,5)
            and estimates.shape==(*truth.shape,len(labels)) and chromosome.shape==(len(truth),)
            and all(np.isfinite(a).all() for a in (estimates,truth,reference)),'Misaligned estimates')
    order,counts,raw=totals(estimates,truth,reference,chromosome,spec)
    sums=raw.mean(0)
    point=sums.sum(0)/len(truth)
    chrom=list(map(str,order))
    runs={}
    for draws in sizes:
        rows=contrasts(names,fields,labels.index(NOMINEE),chrom,counts,sums,draws)
        runs[str(draws)]=rows
        if not any(rows[k]['absolute_gain']>0 for k in ('all','separate')):
            break
    comparisons={k:dict(row,pass_site=all(run[k]['pass_site'] for run in runs.values()))
                 for k,row in rows.items()}
    return dict(genes=len(truth),rotations=truth.shape[1],chromosomes=chrom,
                chromosome_sizes=counts.tolist(),mae=dict(zip(names,point,strict=True)),
                absolute_error_sums=sums.tolist(),rotation_sums=raw.tolist(),
                runs=runs,comparisons=comparisons)


def decisions(group,records):
    require(set(records)==set(panels(group)),'Incomplete group')
    def qualifies(q):
        if not PRIMARY[group]:
            return None
        return all(records[f'{site}_polysome_{q}']['comparisons'][k]['pass_site']
                   for site in PRIMARY[group] for k in LEAD)
    return dict(primary=qualifies(.1),sensitivity=qualifies(1.))


def sources(group,lockpin,records):
    """Match the signed source metadata to the frozen reader's specifications."""
    reader=release.candidate if group=='candidate' else release.secondary
    specs=reader.specification()
    require(set(records)==set(release.SOURCES[group]),'Unexpected source list')
    for site,entry in records.items():
        spec=specs[site]
        origin={k:spec[k] for k in ('url','modified','size','header_sha256','series','project')}
        pin=entry['sha256']
        require(len(pin)==64 and all(c in '0123456789abcdef' for c in pin),'Invalid source digest')
        expected=dict(study=838,synthetic=False,lock=lockpin,group=group,source=site,
                      origin=origin,etag=spec.get('etag'),sha256=pin)
        require(entry==dict(expected,receipt=release.digest(release.encode(expected))),'Wrong source')


def checked(folder,name,files):
    path=release.safe(folder,name)
    require(release.sha(path)==files[name],'Changed member of receipt')
    return path


def packet(folder,name,files,keys):
    with np.load(checked(folder,name,files),allow_pickle=False) as archive:
        require(sorted(archive.files)==sorted(keys),'Unexpected packet keys')
        return {key:archive[key] for key in keys}


def check_baselines(estimates,visible,folds,q):
    """Reconstruct input baselines directly without invoking any predictor."""
    require(not np.any(estimates[:,:,0]),'Nonzero zero predictor')
    for k,triple in enumerate(visible):
        for j in range(4):
            test=folds==j
            levels=[]
            for column in (0,2):
                counts=triple[:,column]
                positive=counts[(~test)&(counts>0)]
                require(len(positive)>0,'Empty training library')
                levels.append(np.log2(1+counts[test]/(q*np.median(positive))))
            change=levels[1]-levels[0]
            require(np.allclose(estimates[test,k,1],change,atol=2e-13,rtol=0.)
                    and np.allclose(estimates[test,k,2],change*.5,atol=2e-13,rtol=0.),
                    'Input-change predictor mismatch')


def preflight(group,acquired,issued,release_home,forecast_home,ref):
    require(set(issued['axis'])==set(SITES[group])
            and set(issued['files'])=={key+'.npy' for key in panels(group)},'Incomplete forecast group')
    files={site+'.npz' for site in SITES[group]}
    require(set(acquired['private'])==files==set(acquired['visible']),'Incomplete acquisition')
    axis=None
    triples={}
    estimates={}
    for site,r in SITES[group].items():
        view=packet(release_home/'visible',site+'.npz',acquired['visible'],('axis','visible'))
        current=view['axis']
        require(current.ndim==1 and current.dtype==np.int64 and len(current)>=10000
                and 0<=current[0] and current[-1]<len(ref.genes) and np.all(np.diff(current)>0)
                and (axis is None or np.array_equal(axis,current))
                and issued['axis'][site]==release.digest(current.astype('<i8').tobytes()),'Wrong coding axis')
        axis=current
        chrom=np.asarray(ref.chromosome)[axis]
        require(len(np.unique(chrom))>=20,'Insufficient chromosomes')
        folds=prior.old.split.split_axis(chrom)
        visible=triples[site]=view['visible']
        require(visible.dtype==np.float64 and visible.shape==(r,len(axis),3)
                and np.isfinite(visible).all() and visible.min()>=0 and visible.max()<2**53
                and np.array_equal(visible,np.floor(visible)),'Invalid visible data')
        for q in SCALES:
            key=f'{site}_polysome_{q}'
            path=checked(forecast_home,key+'.npy',issued['files'])
            x=np.load(path,allow_pickle=False)
            require(x.dtype==np.float64 and x.shape==(len(axis),r,len(issued['labels']))
                    and np.isfinite(x).all(),'Invalid estimate')
            check_baselines(x,visible,folds,q)
            estimates[key]=x
    return axis,chrom,folds,triples,estimates


def evaluate(group, rawroot, forecastroot, output, lockpath, lockpin, forecastpin, nominee):
    """Verify one whole group first, then score and atomically issue its report."""
    require(group in SITES and SITES==release.GROUPS and nominee==NOMINEE,'Unregistered assessment')
    destination=output/group
    require(destination.resolve()==destination and not destination.exists(),'Invalid score destination')
    registration=release.verify(group,lockpath,lockpin)
    require(registration['assessment'].get(PROGRAM)==release.sha(REPO/PROGRAM)
            and registration['plans'].get(PLAN)==PLAN_PIN and FORECAST in registration['forecast'],
            'Unregistered program or plan')
    release_home=rawroot/group
    forecast_home=forecastroot/group
    issued=release.receipt(forecast_home/'issued.json',forecastpin)
    require(issued.get('study')==840 and issued['synthetic'] is False
            and issued['group']==group and issued['lock']==lockpin and issued['nominee']==nominee,
            'Invalid forecast identity')
    labels=issued['labels']
    names,_,fields=roster(labels,nominee)
    acquired=release.receipt(release_home/'issued.json',issued['acquisition'])
    require(acquired['study']==838 and acquired['synthetic'] is False
            and acquired['group']==group and acquired['lock']==lockpin,'Invalid acquisition identity')
    sources(group,lockpin,acquired['sources'])
    ref=release.roster.reference()
    axis,chrom,folds,triples,estimates=preflight(group,acquired,issued,release_home,forecast_home,ref)

    # Do not resolve even a private member path until every visible forecast passes.
    packets={s:packet(release_home/'private',s+'.npz',acquired['private'],('common','raw'))
             for s in SITES[group]}
    release.validate(group,packets,ref)
    for site,p in packets.items():
        require(np.array_equal(p['common'],axis)
                and np.array_equal(p['raw'].reshape(len(axis),4,-1)[:,:3].transpose(2,0,1),triples[site]),
                'Misaligned release')
    records={}
    for key,(site,q) in panels(group).items():
        target,reference=outcomes(packets[site]['raw'],folds,q)
        records[key]=assess(labels,estimates[key],target,reference,chrom)
    report=dict(study=841,group=group,lock=lockpin,acquisition=issued['acquisition'],forecasts=forecastpin,
                labels=labels,nominee=nominee,names=names,fields={k:v.tolist() for k,v in fields.items()},
                seed=SEED,panels=records,decisions=decisions(group,records))
    release.verify(group,lockpath,lockpin)
    release.receipt(forecast_home/'issued.json',forecastpin)
    release.receipt(release_home/'issued.json',issued['acquisition'])
    for folder,files in ((forecast_home,issued['files']),(release_home/'visible',acquired['visible']),
                         (release_home/'private',acquired['private'])):
        for name in files:
            checked(folder,name,files)
    output.mkdir(mode=0o700,parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(dir=output,prefix='.'+group+'-'))
    pin=release.save(stage/'scores.json',report)
    require(release.receipt(stage/'scores.json',pin)==report and not destination.exists()
            and not destination.is_symlink(),'Invalid publication')
    stage.rename(destination)
    return pin
