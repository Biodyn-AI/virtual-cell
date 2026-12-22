"""Study 883 supplement. Which one extra measured protein informs CD4?"""
import csv
import gzip
import json
import sys
from zipfile import ZipFile

import numpy as np
from numpy.lib import format
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor

from scripts import systems_protein_states_run as main
from scripts.five_expected_rank_run import check, checked, digest, pressure, read, write
from scripts.repeat_percentile_projection import project

ROOT=main.ROOT/'cd4'
MARKERS=main.prior.TARGETS[1:]
CONTROLS=('unchanged','predicted','shifted')
LEVELS={'95':.025,'97.5':.0125,'simultaneous':.05/180}


def extract(path,pin,ids):
    """Skip the CD4 entry of every compressed row, decode only the five others."""
    with ZipFile(checked(path,pin)) as source:
        with source.open('ids.npy') as f:
            original=format.read_array(f,allow_pickle=False)
        index={name:j for j,name in enumerate(original)}
        rows=np.array([index[name] for name in ids])
        check(len(index)==768 and len(rows)>0 and np.all(np.diff(rows)>0),'Invalid row correspondence')
        with source.open('y.npy') as f:
            check(format.read_magic(f)==(1,0),'Incorrect source format')
            shape,fortran,dtype=format.read_array_header_1_0(f)
            check(shape==(768,6) and dtype.kind=='i' and not fortran,'Incorrect source axis')
            start=f.tell()
            values=[]
            for row in rows:
                f.seek(start+int(6*row+1)*dtype.itemsize)
                values.append(np.frombuffer(f.read(5*dtype.itemsize),dtype=dtype,count=5))
    values=np.stack(values)
    check(values.min()>=0,'Negative measurement')
    return values


def rank(x):
    return (rankdata(x,axis=1)-.5)/x.shape[1]


def visible(x):
    if x.ndim!=3 or x.shape[-1]!=5:
        raise ValueError('Require exactly five original visible markers')
    return np.concatenate([np.log1p(x.astype(float)),rank(x),np.log1p(x.sum(2,keepdims=True))],axis=2)


def trees(features,y,query,seed):
    fit=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=6,max_features=.8,
                            n_jobs=1,random_state=seed)
    fit.fit(features.reshape(-1,11),rank(y).reshape(-1,6))
    return fit.predict(query.reshape(-1,11)).reshape(*query.shape[:-1],6)


def coefficients(x,y,queries):
    residuals=[]
    for j in range(4):
        test=np.arange(128)//32==j
        z=trees(x[:,~test],y[:,~test],x[:,test],883+j)
        r=rank(y[:,test])-z
        residuals.append(r-r.mean(1,keepdims=True))
    residual=np.concatenate(residuals,axis=1).reshape(-1,6)
    other=residual[:,1:]
    beta=(residual[:,0]@other)/((other**2).sum(0)+5)
    predicted=trees(x,y,np.vstack(queries),887)
    split=np.split(predicted,np.cumsum(list(map(len,queries)))[:-1])
    return beta,[project(m-m.mean(0)+.5) for m in split]


def effect(anchor,beta,extra,substitute):
    n=len(anchor)
    if anchor.shape!=(n,2) or extra.shape!=(n,) or substitute.shape!=(n,) or extra.dtype.kind not in 'iu':
        raise ValueError('Expected exactly one additional measured channel')
    innovation=(rankdata(extra)-.5)/n-anchor[:,1]
    direct=anchor[:,0]
    return project(np.column_stack([direct+beta*innovation,direct,
                                    direct+beta*(substitute-anchor[:,1]),
                                    direct+beta*np.roll(innovation,1)]))


def score(loss,index,sizes=(16384,65536)):
    n=len(loss)
    avg=loss.mean(0)
    removed=(loss.sum(0)-loss)/(n-1)
    draws={str(d):main.ceiling.counts(n,index,d)@loss/n for d in sizes}
    rows={}
    for j,name in enumerate(CONTROLS,1):
        gap=avg[j]-avg[0]
        omit=100*(removed[:,j]-removed[:,0])/removed[:,j]
        info=dict(loss=avg[0],rival=avg[j],gain=gap,percent=100*gap/avg[j],
                  omissions=omit.tolist(),absolute={},relative={})
        for size,v in draws.items():
            raw=v[:,j]-v[:,0]
            for k,change in (('absolute',raw),('relative',100*raw/v[:,j])):
                info[k][size]={key:np.quantile(change,[q,1-q]).tolist() for key,q in LEVELS.items()}
        info['stable']=bool(min(gap,min(omit),*[m['simultaneous'][0] for m in info['absolute'].values()])>0)
        rows[name]=info
    return rows


def sources(lock):
    for line in checked(ROOT/'frozen.sha256',lock).read_text().splitlines():
        sha,name=line.split('  ',1)
        checked(ROOT/name,sha)
    for name,pin in read(ROOT/'program.json').items():
        checked(main.prior.REPO/name,pin)
    checked(main.adaptive.ROOT/'SHA256SUMS',main.ARCHIVE)
    cohort=read(checked(main.prior.BANK/'manifest.json',main.prior.MANIFEST))
    check(list(cohort['sites'])==main.prior.SITES and cohort['targets']==['CD4',*MARKERS],
          'Changed sites or marker order')
    return cohort


def export(lock):
    cohort=sources(lock)
    folder=ROOT/'inputs'
    folder.mkdir()
    files={}
    for site,people in cohort['sites'].items():
        pressure()
        visible_x=[]
        refs=[]
        query=[]
        anchors=[]
        axes=[]
        index=main.prior.SITES.index(site)//2
        location=main.adaptive.ROOT/str(index)
        receipt=read(checked(location/'issued.json',main.ISSUED[index]))
        check(site in receipt['pair'] and site not in receipt['allowed']
              and receipt['methods'][0]=='adaptive_joint','Invalid CD4 baseline')
        for person,pin in people.items():
            name=person+'.npz'
            with np.load(checked(main.prior.BANK/'inputs'/name,pin)) as f, \
                 np.load(checked(location/name,receipt['files'][name])) as old:
                np.testing.assert_array_equal(f['ids'],old['ids'])
                check(not np.intersect1d(f['ids'],f['reference_ids']).size,'Reused example')
                visible_x.append(f['x'])
                refs.append(f['y'])
                query.append(visible(f['query'][None])[0])
                anchors.append(old['pred'][0])
                axes.append(f['ids'])
        # Fit and finalize baseline parameters before decoding any extra observation.
        beta,tree=coefficients(visible(np.stack(visible_x)),np.stack(refs),query)
        observed=[]
        for person,ids in zip(people,axes,strict=True):
            record=cohort['sources'][site][person]
            base=main.prior.BANK.parent/record['source']/record['prefix']
            observed.append(extract(base/'outcomes'/(person+'.npz'),record['outcomes'],ids))
        for j,k in enumerate(MARKERS):
            file=site+'_'+k+'.npz'
            with (folder/file).open('xb') as f:
                np.savez(f,ids=np.concatenate(axes),ends=np.cumsum(list(map(len,axes))),
                         anchor=np.vstack(anchors)[:,[0,j+1]],extra=np.vstack(observed)[:,j],
                         substitute=np.vstack(tree)[:,j+1],beta=beta[j],marker=k)
            files[file]=digest(folder/file)
        print('Exported',site,len(axes),pressure(),flush=True)
    return write(folder/'issued.json',dict(lock=lock,files=files,parents=main.ISSUED))


def receipt(lock,pin):
    info=read(checked(ROOT/'inputs/issued.json',pin))
    check(info['lock']==lock and info['parents']==list(main.ISSUED) and
          set(info['files'])=={s+'_'+k+'.npz' for s in main.prior.SITES for k in MARKERS},
          'Unexpected masking receipt')
    return info['files']


def issue(lock,pin,marker):
    check(marker in MARKERS,'Forbidden marker')
    sites=sources(lock)['sites']
    inputs=receipt(lock,pin)
    folder=ROOT/marker
    folder.mkdir()
    files={}
    for site,people in sites.items():
        name=site+'_'+marker+'.npz'
        with np.load(checked(ROOT/'inputs'/name,inputs[name])) as panel:
            check(str(panel['marker'])==marker and len(people)==len(panel['ends']),'Mismatched marker')
            y=[]
            start=0
            for end in panel['ends']:
                y.append(effect(panel['anchor'][start:end],float(panel['beta']),panel['extra'][start:end],
                                panel['substitute'][start:end]))
                start=end
            file=site+'.npz'
            with (folder/file).open('xb') as f:
                np.savez(f,ids=panel['ids'],estimates=np.vstack(y))
            files[file]=digest(folder/file)
    return write(folder/'issued.json',dict(lock=lock,inputs=pin,marker=marker,files=files))


def evaluate(lock,pin,pins):
    cohort=sources(lock)
    inputs=receipt(lock,pin)
    issued={}
    for marker,sha in zip(MARKERS,pins,strict=True):
        report=read(checked(ROOT/marker/'issued.json',sha))
        check(report['lock']==lock and report['inputs']==pin and report['marker']==marker and
              set(report['files'])=={s+'.npz' for s in cohort['sites']},'Incomplete issuance')
        issued[marker]={k:checked(ROOT/marker/k,v) for k,v in report['files'].items()}
    # Only the assessment can decode query CD4, after all five marker runs.
    answer=main.previous.reader()
    sites={}
    verification={}
    total=0
    peak=0.
    for i,(site,people) in enumerate(cohort['sites'].items()):
        pressure()
        labels=[answer(site,key) for key in people]
        axes=[]
        for key,sha in people.items():
            with np.load(checked(main.prior.BANK/'inputs'/(key+'.npz'),sha)) as f:
                axes.append(f['ids'])
        rows={}
        participants=[]
        ends=np.cumsum(list(map(len,axes)))
        total+=int(ends[-1])
        for j,marker in enumerate(MARKERS):
            source=site+'_'+marker+'.npz'
            with np.load(checked(ROOT/'inputs'/source,inputs[source])) as panel, \
                 np.load(issued[marker][site+'.npz']) as f:
                np.testing.assert_array_equal(np.concatenate(axes),panel['ids'])
                np.testing.assert_array_equal(panel['ids'],f['ids'])
                np.testing.assert_array_equal(panel['ends'],ends)
                np.testing.assert_array_equal(panel['extra'],np.vstack(labels)[:,j+1])
                y=f['estimates']
                beta=float(panel['beta'])
                base=panel['anchor']
                proxy=panel['substitute']
            losses=[]
            for t,truth in enumerate(labels):
                section=slice(0 if t==0 else ends[t-1],ends[t])
                base4,other=base[section].T
                n=len(truth)
                measured=(rankdata(truth[:,j+1])-.5)/n
                delta=beta*(measured-other)
                recovered=np.stack([base4+delta,base4,base4+beta*(proxy[section]-other),
                                    base4+delta[np.arange(n)-1]],axis=1)
                peak=max(peak,float(abs(project(recovered)-y[section]).max()))
                assert peak<1.e-12
                np.testing.assert_allclose(base4,y[section,1],atol=1.e-11,rtol=0.)
                target=(rankdata(truth[:,0])-.5)/n
                losses.append(((y[section]-target[:,None])**2).mean(0))
            loss=np.asarray(losses)
            if participants:
                np.testing.assert_allclose(loss[:,1],participants[0][:,1],atol=1.e-13,rtol=0.)
            participants.append(loss)
            contrasts=score(loss,i)
            rows[marker]=dict(beta=beta,comparisons=contrasts,stable=all(k['stable'] for k in contrasts.values()))
        file=site+'_losses.npy'
        with (ROOT/file).open('xb') as out:
            np.save(out,np.stack(participants))
        verification[site]=dict(people=len(people),rows=int(ends[-1]),losses=digest(ROOT/file))
        sites[site]=rows
        print('Compared',site,[k for k,r in rows.items() if r['stable']],flush=True)
    check(total==107323,'Incomplete diagnostic')
    with (ROOT/'summary.csv').open('x') as out:
        writer=csv.writer(out,lineterminator='\n')
        writer.writerow(['site','extra','robust','beta','control','mse','rival_mse','gain_pct',
                         'worst_omission_pct','draws','low_simultaneous','high_simultaneous'])
        for site,rows in sites.items():
            for marker,r in rows.items():
                for control,m in r['comparisons'].items():
                    for size,levels in m['relative'].items():
                        writer.writerow([site,marker,r['stable'],r['beta'],control,m['loss'],m['rival'],
                                         m['percent'],min(m['omissions']),size,*levels['simultaneous']])
    final=dict(study='883-CD4',lock=lock,inputs=pin,issued=pins,sites=sites,checked=verification,
               reconstruction_error=peak,simultaneous=1-.05/90)
    with (ROOT/'comparisons.json.gz').open('xb') as out:
        out.write(gzip.compress(json.dumps(final,allow_nan=False).encode(),mtime=0))
    return digest(ROOT/'comparisons.json.gz')


if __name__=='__main__':
    phase,lock,*args=sys.argv[1:]
    check(phase in ('export','issue','evaluate'),'Unrecognized phase')
    if phase=='export':
        sha=export(lock)
    elif phase=='issue':
        sha=issue(lock,*args)
    else:
        sha=evaluate(lock,args[0],args[1:])
    print('Saved',phase,sha,flush=True)
