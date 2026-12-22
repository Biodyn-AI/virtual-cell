"""1022. Check saved trajectories, assigned measurements, losses and paired chromosome decisions."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import sys
import numpy as np
from scipy.linalg import expm
from scipy.special import gammainc
from scripts import systems_pause as model
from scripts import systems_rna_filter_score as historical
from vhcell import systems_pause as kinetics

HOME = model.HOME
PRIOR = 'b449ae2b1349720522ca335f744b314902c9911ccedd333c9f9d5cbe9924cf45'
ISSUE = 'd59546f276d904d621c40a05de15e8fb07ce0a4c288308a822500ce64b22cc36'
SPEC = '7da63d57d5ae8d654ee5b4474c5145e171b9de1bad3c5cb4d6cd59cede6a7ba7'
MODES = ('coupled','zero','half_step','fixed','instant','median','shuffle','fast','slow','legacy')
EXTRA = ['1022.'+k for k in ('coupled','fixed','instant','median','shuffle','fast','slow')]
NOMINEE = EXTRA[0]
PRIMARY = ['GSE69822_coding','GSE69822_modeled','Weizmann_coding','Weizmann_modeled']


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path,pin):
    assert digest(path)==pin,path
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:
        return json.load(f)


def near(x,y,tol=1.e-10):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0.)
    return float(np.max(np.abs(np.asarray(x)-np.asarray(y)),initial=0.))


def mechanism():
    """Solve the four states and the conserved input in an augmented linear system."""
    rng = np.random.default_rng(42)
    residence = np.geomspace(.04,1000.,37)
    initial = rng.uniform(.2,2.,(len(residence),4))
    drive,on,off = rng.uniform(.1,2.4,(3,len(residence)))
    matrix = np.zeros((5,5))
    matrix[:4,:4] = np.eye(4,k=-1)-np.eye(4)
    matrix[0,-1] = 1.
    gaps = dict(matrix=0.,constant=0.,pause=0.)
    for dt in (.125,.25,.5,1.):
        result = kinetics.transit(initial,drive,residence,dt)
        exact = [(expm(matrix*(4.*dt/t))@np.r_[x,d])[:4]
                 for t,x,d in zip(residence,initial,drive,strict=True)]
        step = 1.+(drive[:,None]-1.)*gammainc(np.arange(1,5),4.*dt/residence[:,None])
        paused = [(expm(dt*np.array([[-(1.+r)/20.,b/10.],[0.,0.]]))@np.array([p,1.]))[0]
                   for r,b,p in zip(off,on,initial[:,0],strict=True)]
        gaps['matrix'] = max(gaps['matrix'],near(result,exact))
        gaps['constant'] = max(gaps['constant'],near(step,kinetics.transit(np.ones_like(initial),drive,residence,dt)))
        gaps['pause'] = max(gaps['pause'],near(paused,kinetics.pause_step(initial[:,0],on,off,dt)))
    return gaps


def registry(labels):
    """Enumerate quartile pairs in lexical index order. Keep the 732 columns in that same order."""
    k = len(labels)
    m = k-len(EXTRA)
    assert labels[m:]==EXTRA and len(set(labels))==k
    x,y = np.triu_indices(k,1)
    names = list(labels)+[f'{percent}%:{labels[i]}+{labels[j]}' for i,j in zip(x,y) for percent in (25,50,75)]
    a = np.r_[np.arange(k),np.repeat(x,3)]
    b = np.r_[np.arange(k),np.repeat(y,3)]
    fraction = np.r_[np.ones(k),np.tile([.25,.5,.75],len(x))]
    allowed = (a!=m)&(b!=m)
    before = b<m
    old = np.array([i<87 or label.startswith('731.') for i,label in enumerate(labels)])
    direct = old|(np.arange(k)>m)
    groups = dict(field=allowed,single=allowed&(a==b),historical=before,new=allowed&~before,
                  own_pairs=~allowed&(a!=b),controls=old[a]&old[b],direct=direct[a]&direct[b],
                  direct_single=(a==b)&direct[a])
    return names,np.column_stack([a,b,fraction]),{q:np.flatnonzero(z) for q,z in groups.items()},np.flatnonzero(before)


def align(meta,minutes,obs,axis,roster):
    symbols,times,y = obs
    lookup = {s:i for i,s in enumerate(meta['genes'])}
    assert len(set(symbols))==len(symbols) and len(lookup)==len(meta['genes'])
    direct = meta['modeled']
    reach = meta['pathway_reachable']|meta['gpr_reachable']
    selected = dict(modeled=direct,coding=np.ones_like(direct),peers=~direct&reach,
                    other=~direct&~reach)[axis]
    ids = np.array([i for i,s in enumerate(symbols) if s in lookup and selected[lookup[s]]],int)
    index = np.array([lookup[symbols[i]] for i in ids],int)
    timeslots = np.array([list(minutes).index(t) for t in times])
    mask = np.isfinite(y[ids])
    g,t = np.where(mask)
    coverage = dict(assigned=len(ids),measured=int(mask.any(1).sum()),observations=len(g),minutes=list(map(int,times)))
    cmap = {s:i for i,s in enumerate(roster)}
    chrom = np.array([cmap[c] for c in meta['chromosome'][index[g]]])
    return coverage,index[g],timeslots[t],chrom,y[ids[g],t]


def draws(counts,n,seed):
    width = counts.shape[1]
    samples = np.random.default_rng(seed).integers(width,size=(n,width))
    hist = np.bincount((samples+width*np.arange(n)[:,None]).ravel(),minlength=n*width).reshape(n,width)
    w = np.vstack([np.ones(width),1.-np.eye(width),hist])
    totals = w@counts.T
    assert (totals>0.).all()
    return np.hstack([w/t[:,None] for t in totals.T])/len(counts)


def quantiles(x):
    """Linearly interpolate exact order statistics without a percentile helper."""
    pos = (len(x)-1)*np.array([.025,.975,.0125,.9875,.00625,.99375])
    lo = np.floor(pos).astype(int)
    z = np.partition(x,np.r_[lo,lo+1])
    return z[lo]+(z[lo+1]-z[lo])*(pos-lo)


def check_rows(values,counts,names,k,groups,rows,n,seed):
    assert values.shape==(*counts.shape,len(names)) and (values>=0.).all() and np.isfinite(values).all()
    assert (values[counts==0]==0.).all()
    flat = values.reshape(-1,len(names))
    w = draws(counts,n,seed)
    point = w[0]@flat
    position = {name:i for i,name in enumerate(names)}
    candidate = position[NOMINEE]
    listed = {r['comparison']:r for r in rows}
    assert len(listed)==len(rows)
    fixed = set(range(k))
    retained = {}
    for key,ids in groups.items():
        row = listed[key]
        winner = position[row['winner']]
        assert winner in ids and row['rivals']==len(ids)
        near(point[ids].min(),point[winner],1.e-12)
        fixed.add(winner)
        floor = np.zeros(len(ids))
        for table,sizes in zip(values,counts):
            present = sizes>0
            mean = table[present]/sizes[present,None]
            floor += (mean[:,ids]-mean[:,[winner]]).min(0)
        retained[key] = ids[floor<=1.e-10]
        assert row['retained']==len(retained[key])
    assert set(listed)==set(groups)|{names[i] for i in fixed-{candidate}}
    best = minima(flat,w,retained)
    own = w@flat[:,candidate]
    errors = dict(point=0.,omission=0.,interval=0.,percentage=0.)
    criteria = {}
    for key,row in listed.items():
        assert row['model']==NOMINEE and row['draws']==n
        if key in groups:
            rival = best[key]
        else:
            assert row['winner']==key and row['rivals']==1
            rival = w@flat[:,position[key]]
        gain = rival-own
        percentage = np.divide(100*gain,rival,out=np.full_like(gain,np.nan),where=rival>0.)
        errors['point'] = max(errors['point'],near([row['loss'],row['rival_loss'],row['gain']],
                                                   [own[0],rival[0],gain[0]]))
        assert row['undefined']==int(np.sum(rival[-n:]==0.))
        if rival[0]>0:
            errors['percentage'] = max(errors['percentage'],near(percentage[0],row['gain_pct']))
        else:
            assert row['gain_pct'] is None
        errors['omission'] = max(errors['omission'],near(row['omissions'],gain[1:-n]))
        for metric,arr,suffix in [('interval',gain,''),('percentage',percentage,'_pct')]:
            reported = [row[side+suffix+'_'+width] for width in ('95','97_5','98_75') for side in ('lower','upper')]
            if not np.isfinite(arr[-n:]).all():
                assert reported==[None]*6
            else:
                computed = quantiles(arr[-n:])
                errors[metric] = max(errors[metric],near(reported,computed))
                if not suffix and key in ('direct','731.coupled',*EXTRA[1:5]):
                    criteria[key] = dict(lower_97_5=float(computed[2]),omissions=arr[1:-n].tolist())
    return dict(rows=len(rows),omissions=len(rows)*counts.shape[1],errors=errors,criteria=criteria)


def minima(flat,w,groups):
    """Collapse exact duplicates inside disjoint membership classes before multiplying."""
    bits = np.zeros(flat.shape[1],np.uint16)
    for i,ids in enumerate(groups.values()):
        bits[ids] |= 1<<i
    out = {k:np.full(len(w),np.inf) for k in groups}
    for mask in np.unique(bits):
        if not mask:
            continue
        x = np.ascontiguousarray(flat[:,bits==mask].T)
        # Equality here is over all series and chromosomes, not just the overall loss.
        _,unique = np.unique(x.view(np.dtype((np.void,x.shape[1]*x.itemsize))),return_index=True)
        best = np.full(len(w),np.inf)
        for start in range(0,len(unique),256):
            block = w@x[unique[start:start+256]].T
            np.minimum(best,block.min(axis=1),out=best)
        for i,k in enumerate(out):
            if mask&(1<<i):
                np.minimum(out[k],best,out=out[k])
    return out


def remeasure(names,spec,raw,index,clock,chrom,answer,actual):
    """Rebuild the small kinetic field from single trajectories and the measured observations."""
    curves = {names.index(k):v[clock,index] for k,v in raw.items()}
    active = np.isin(spec[:,:2],list(curves)).all(1)
    ids = np.flatnonzero(active)
    errors = []
    for i,j,r in spec[ids]:
        mixed = r*curves[i]+(1.-r)*curves[j]
        errors.append(np.bincount(chrom,abs(mixed-answer),minlength=len(actual)))
    # Absolute tolerance in summed log2 units allows for the long sums across genes.
    gap = near(np.array(errors).T,actual[:,ids],5.e-8)
    return gap,len(ids)


def verify_manifest(filename,pin):
    path = HOME/filename
    assert digest(path)==pin
    for line in path.read_text().splitlines():
        sha,name = line.split('  ',1)
        assert digest(HOME/name)==sha==digest(Path(name).relative_to('repo'))


def arrays(folder,receipt,key):
    path = folder/key
    assert digest(path)==receipt['files'][key]
    with np.load(path) as a:
        return dict(a)


def by_group(fields,forced,threshold):
    counts,changed,coordinates = {},{},-len(forced)
    for name,x in fields.items():
        if name in ('protein','site_abundance'):
            continue
        moved = np.any(abs(x)>threshold,axis=0)
        if name=='activity':
            moved[forced] = False
        counts[name] = int(moved.sum())
        coordinates += moved.size
        if name in ('translation','rna','young','mature'):
            changed[name] = int(np.sum(np.any(moved.reshape(len(moved),-1),axis=1)))
    return dict(by_group=counts,genes=changed,changed=sum(counts.values()),coordinates=coordinates)


def simulation(pin):
    record = read(HOME/'issued.json',pin)
    assert record['study']==1022 and record['plan']==model.PLAN
    assert record['prior']==ISSUE and list(record['modes'])==list(MODES)
    assert set(record['files'])=={k+'.npz' for k in MODES}
    assert record['states']==368880 and digest(Path('docs/systems_pause_plan.md'))==record['plan']
    verify_manifest('frozen.sha256',record['lock'])
    directory = model.folder('sequence-cell')/'issued'
    prior = read(directory/'issued.json',ISSUE)
    for name,pin0 in prior['code'].items():
        assert digest(Path(name))==pin0
    old = arrays(directory,prior,'coupled.npz')
    axes = ('genes','nodes','minutes','forced','partners')
    n,t = len(old['genes']),len(old['minutes'])
    assert (n,t,len(old['nodes']),len(old['partners']))==(19301,16,6543,3454)
    assert len(set(old['genes']))==n and record['minutes']==old['minutes'].tolist()
    meta = {}
    for kind,name,key in [('atlas','atlas','metadata.npz'),('graph','phosphosites','graph.npz')]:
        root = model.folder(name)/'issued'
        info = read(root/'issued.json',prior['inputs'][kind])
        meta[kind] = arrays(root,info,key)
        np.testing.assert_array_equal(meta[kind]['genes'],old['genes'])
    targets = meta['graph']['substrate_gene']
    clock = model.folder('response-clock')/'issued/clocks.npz'
    assert digest(clock)==prior['reference']['response-clock']
    with np.load(clock) as f:
        np.testing.assert_array_equal(old['genes'],f['genes'])
        young = 120./(120.+np.exp2(f['location']))
    arch = model.folder('architecture')/'issued/architecture.npz'
    assert digest(arch)==prior['reference']['architecture']
    with np.load(arch) as f:
        np.testing.assert_array_equal(old['genes'],f['genes'])
        span,ok = f['genomic_span_nt'],f['valid']
    assert int(ok.sum())==18967
    median = np.quantile(span[ok],.5)
    span0 = np.where(ok,span,median)
    report = dict(operators=mechanism(),modes={},states=record['states'])
    curves = {label:{'731.coupled':old[label],'zero':np.zeros_like(old[label])} for label in ('rna','protein')}
    for mode in MODES:
        obs = arrays(HOME/'issued',record,mode+'.npz')
        note = record['modes'][mode]
        assert note==json.loads((HOME/'issued'/(mode+'.json')).read_bytes())
        assert note['mode']==mode and note['file']==record['files'][mode+'.npz'] and note['lock']==record['lock']
        assert set(obs)==set(old)|{'pause','travel'}
        for key in axes:
            np.testing.assert_array_equal(obs.pop(key),old[key])
        assert obs['pause'].shape==(t,n) and obs['travel'].shape==(t,n,4)
        for key,x in obs.items():
            assert np.isfinite(x).all() and np.max(abs(x[0]))<1.e-10
            if key in old:
                assert old[key].shape==x.shape
        assert np.min(obs['provisional'])>=0 and np.max(abs(obs['activity']))<=1.
        assert np.min(np.exp2(obs['travel']))>0. and np.min(np.exp2(obs['pause']))>0.
        assert np.max(obs['site'])<1.
        for limit in (.001,.01):
            changes = by_group(obs,old['forced'],limit)
            assert changes==note['changes'][str(limit)] and changes['coordinates']==record['states']
        bounds = note['bounds']
        assert 0<bounds['free_min']<=1.<=bounds['free_max'] and bounds['minimum']>0. and 0<=bounds['mass']<1.e-9
        expected = span0
        if mode=='median':
            expected = np.full_like(span0,median)
        if mode=='shuffle':
            expected = span0[np.random.default_rng(1022).permutation(n)]
        speed = dict(fast=4000.,slow=1000.).get(mode,2000.)
        near(kinetics.travel_minutes(span,ok,mode),expected/speed)
        amount = young*np.exp2(obs['young'])+(1.-young)*np.exp2(obs['mature'])
        amount[:,old['partners']] += obs['provisional']
        check = dict(protein=near(np.log2(amount),obs['protein']),
                     abundance=near(obs['site']+obs['protein'][:,targets],obs['site_abundance']),
                     mass_bound=bounds['mass'],changed=note['changes']['0.001']['changed'])
        if mode=='coupled':
            coupled = obs
        if mode in ('legacy','zero','half_step'):
            keys = [k for k in obs if mode!='legacy' or k in old]
            reference = old if mode=='legacy' else coupled
            diff = {k:float(np.max(abs(obs[k]-(reference[k] if mode!='zero' else 0.)))) for k in keys}
            assert diff==record['checks'][mode]
            if mode=='half_step':
                assert max(diff[k] for k in ('rna','protein'))<.001
            else:
                assert max(diff.values())<dict(legacy=1.e-9,zero=1.e-10)[mode]
            check['gap'] = diff
        else:
            for k in curves:
                curves[k]['1022.'+mode] = obs[k]
        report['modes'][mode] = check
    return report,meta['atlas'],record['minutes'],curves


def common(*experiments):
    def available(obs):
        genes,times,y = obs
        ix, = np.flatnonzero(times==1440)
        return {s:float(a) for s,a in zip(genes,y[:,ix],strict=True) if np.isfinite(a)}
    matrices = [available(obs) for obs in experiments]
    symbols = sorted(set.intersection(*(set(tab) for tab in matrices)))
    return [(np.array(symbols),np.array([1440]),np.array([[tab[s]] for s in symbols])) for tab in matrices]


def assays(pins):
    folders = read(model.folder('rna-filter-test')/'spec.json',SPEC)['folders']
    assert pins=={'596':historical.RNA,'597':historical.PROTEIN,'602':historical.LATE}
    observations = {}
    for key,pin in pins.items():
        folder = Path(folders[key])
        design,hashes = historical.load_design(folder,pin)
        if key=='597':
            design = {'protein':design}
        for name,entry in design.items():
            observations[name] = historical.assay(folder,name,entry,hashes)
    observations['matched_rna'],observations['matched_protein'] = common(
            observations['GSE282654'],observations['protein'])
    return observations


def decision(records):
    direct = [q for k in PRIMARY for q in (
        *records[k]['direct']['omissions'],records[k]['direct']['lower_97_5'])]
    tests = [records[k][arm]['lower_97_5'] for k in PRIMARY for arm in
             ('731.coupled','1022.fixed','1022.instant','1022.median','1022.shuffle')]
    return min(direct)>0.,min(direct+tests)>0.


def packet(directory,pin):
    info = read(directory/'comparisons.json.gz',pin)
    path = directory/'totals.npz'
    assert digest(path)==info['totals'] and info['seed']==637
    with np.load(path) as a:
        np.testing.assert_array_equal(a['series'],info['series'])
        np.testing.assert_array_equal(a['chromosome'],info['genes_by_chromosome'])
        return info,a['counts'],a['values']


def panel(key,old,current,bank,meta,minutes,observations,raw):
    prior = model.folder('translation-cell-test')/'scores'
    info,counts,values = packet(HOME/'scores'/key,current['files'][key])
    receipt,n0,original = packet(prior/key,old['files'][key])
    names,spec,groups,old_ids = bank
    assert receipt['series']==info['series'] and receipt['genes_by_chromosome']==info['genes_by_chromosome']
    np.testing.assert_array_equal(counts,n0)
    np.testing.assert_array_equal(values[:,:,old_ids],original)
    copied = int(original.size)
    del original
    base,axis = key.rsplit('_',1)
    kind = 'protein' if base.endswith('protein') else 'rna'
    models = current['models'][kind]
    roster = info['genes_by_chromosome']
    peak,entries = 0.,0
    for j,series in enumerate(info['series']):
        coverage,genes,times,labels,y = align(meta,minutes,observations[series],axis,roster)
        assert current['coverage'][series+'_'+axis]==coverage
        np.testing.assert_array_equal(np.bincount(labels,minlength=len(roster)),counts[j])
        gap,num = remeasure(models,spec,raw,genes,times,labels,y,values[j])
        peak = max(gap,peak)
        entries += num*len(roster)
    assert list(info['runs'])==['16384'] and list(info['runs']['16384'])==[NOMINEE]
    rows = info['runs']['16384'][NOMINEE]
    review = check_rows(values,counts,names,len(models),groups,rows,16384,637)
    review.update(inherited_totals=copied,remeasured_totals=entries,remeasured_gap=peak)
    return review,rows


def verify_summary(key,rows,reader):
    for row in rows:
        printed = next(reader)
        expected = dict(panel=key,**{k:v for k,v in row.items() if k not in ('omissions','retained')},
                        omission_min=min(row['omissions']),omission_max=max(row['omissions']))
        assert printed=={k:str(v) if v is not None else '' for k,v in expected.items()}


def main(pin):
    assert __debug__
    receipt = read(HOME/'scores/comparisons.json.gz',pin)
    assert receipt['study']==1022 and receipt['prior']==PRIOR and receipt['plan']==model.PLAN
    verify_manifest('assessment.sha256',receipt['assessment'])
    old = read(model.folder('translation-cell-test')/'scores/comparisons.json.gz',PRIOR)
    assert old['study']==732 and old['issued']['731']==ISSUE
    assert len(receipt['files'])==44 and set(receipt['files'])==set(old['files'])
    assert receipt['assays']==old['assays'] and receipt['coverage']==old['coverage']
    assert receipt['models']=={k:labels+EXTRA for k,labels in old['models'].items()}
    review,meta,minutes,curves = simulation(receipt['issued'])
    observed = assays(receipt['assays'])
    print('Simulation checks complete',flush=True)
    stats,chosen,registry_size = {},{},{}
    banks = {k:registry(labels) for k,labels in receipt['models'].items()}
    for kind,(_,_,groups,_) in banks.items():
        registry_size[kind] = {k:len(ids) for k,ids in groups.items()}
    path = HOME/'summary.csv.gz'
    with gzip.open(path,'rt',newline='') as f:
        reader = csv.DictReader(f)
        for key in receipt['files']:
            historical.normal_pressure()
            kind = 'protein' if key.rsplit('_',1)[0].endswith('protein') else 'rna'
            stats[key],rows = panel(key,old,receipt,banks[kind],meta,minutes,observed,curves[kind])
            verify_summary(key,rows,reader)
            chosen[key] = stats[key]['criteria']
            print(key,stats[key]['errors'],flush=True)
        assert next(reader,None) is None
    passed,attribution = decision(chosen)
    assert (passed,attribution)==(receipt['passed'],receipt['attribution'])
    counts = {k:sum(r[k] for r in stats.values()) for k in ('rows','omissions','inherited_totals','remeasured_totals')}
    errors = {k:max(r['errors'][k] for r in stats.values()) for k in next(iter(stats.values()))['errors']}
    record = dict(study=1022,scores=pin,issued=receipt['issued'],prior=PRIOR,summary=digest(path),
                  reviewer=digest(Path(__file__)),simulation=review,groups=registry_size,panels=stats,
                  passed=passed,attribution=attribution,totals=counts,errors=errors,
                  remeasured=['zero','731.coupled',*EXTRA],draws=16384)
    dest = HOME/'verification.json'
    with dest.open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')
    print('Verified',digest(dest),flush=True)


if __name__=='__main__':
    main(*sys.argv[1:])
