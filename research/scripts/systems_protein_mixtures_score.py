"""965. Hold two protein sites out together and test transfer through reference associations."""
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np
from scipy.stats import rankdata

from scripts import systems_protein_repeatability_score as earlier
from scripts import systems_protein_adaptive as adapt
from scripts.five_expected_rank_run import checked,check,read,write,digest,pressure
from scripts.repeat_percentile_projection import project


prior,base,old,ceiling = earlier.prior,earlier.base,earlier.model,earlier.ceiling
RAW = prior.BASE/'2026-12-19-systems-protein-mixtures'
ISSUE = 'fef1382ae1b6a4e8c18ee5fa99f331934dc7563f3b254686b988b4d36c21ccc5'
PLAN = 'f5a3bad6ffe78c321b9c7f44d85ca49d900ec8560556904e9995e8ba540418e5'
PREVIOUS = '4debfc20d50c7c20ccd28e7fd5e9fdb8f5184851aae6a21b280ea7eca8988ad1'
PINS = ['dc5077fc3a7ad01a72e5ffafc9203763fdfc1eec65b771a8fd561ad5825592cf',
        '5c2726959efda739337ef1069b45c3326027220e45ed051bcb0c7c8b041d0a37',
        '4cc8f906b3152082ad78c4fc80fe767c7825633cc0a3318088459e07a47764fc']
NETWORKS = ['mixtures964/'+str(k) for k in (5964,6964,7964,'prior','peer','displaced','natural','permuted','shift')]
VARIANTS = ('shift','natural','permuted','peer','displaced','prior','no_association','direct','rotated','mean')
NAMES = ['population965']+['population965/'+k for k in VARIANTS[1:]]+NETWORKS
INDEX = 251
REQUIRED = ['full','previous',NAMES[1],NAMES[2],NAMES[4],NAMES[6]]
ANCHOR = [146,150,154,181]


def associations(refs):
    check(refs.ndim==3 and refs.shape[1:]==(128,6) and len(refs)>1,'Reference count')
    centered = (rankdata(refs,axis=1)-64.5)/128
    own = (centered.transpose(0,2,1)@centered)*(12/128)
    own[:,np.arange(6),np.arange(6)] = 0.
    peers = (own.sum(0)-own)/(len(own)-1)
    return own,peers,(refs==0).mean(1)-.5


def channels(a,d,p,l,z,rotate=False):
    if rotate:
        p = np.roll(p,(1,1),axis=(0,1))
        l = np.roll(l,(1,1),axis=(0,1))
    terms = np.stack([d@l,d@(p-l),a@(p-l),2*d*a,d*z])
    return terms-terms.mean(1,keepdims=True)


def design(bank,pred,p,l,z):
    a = bank[ANCHOR].mean(0)-.5
    lookup = dict(zip(NETWORKS,pred,strict=True))
    forecasts = np.stack([lookup['mixtures964/'+k] for k in VARIANTS[:6]])
    features = [channels(a,x-.5-a,p,l,z) for x in forecasts]
    features.append(channels(a,forecasts[0]-.5-a,p,l,z,True))
    # Keep the 285 original columns in order, then six direct estimates and seven sets of five.
    return np.concatenate([bank,forecasts,*features])


def selections():
    original = np.arange(215)
    signed = np.arange(215,285)
    for i,mode in enumerate(VARIANTS):
        network = i if i<6 else 0
        block = 6 if mode=='rotated' else network
        ids = np.arange(291+block*5,296+block*5)
        if mode=='no_association':
            ids = ids[3:]
        if mode=='direct':
            ids = ids[:0]
        yield mode,np.r_[original,285+network,signed,ids]


def inputs(sites,site,folder,replay,note):
    axes,refs = [],[]
    for key,pin in sites[site].items():
        with np.load(checked(prior.BANK/'inputs'/(key+'.npz'),pin)) as f:
            axes.append(f['ids'])
            refs.append(f['y'])
    matrices = list(zip(*associations(np.stack(refs)),strict=True))
    file = site+'.npz'
    with np.load(checked(RAW/file,note['files'][file])) as f:
        np.testing.assert_array_equal(f['ids'],np.concatenate(axes))
        np.testing.assert_array_equal(f['ends'],np.cumsum(list(map(len,axes))))
        check(f['names'].tolist()==NETWORKS,'Network order')
        parts = np.split(f['pred'],f['ends'][:-1],axis=1)
    for key,ids,pred,t in zip(sites[site],axes,parts,matrices,strict=True):
        name = key+'.npz'
        with np.load(checked(folder/name,replay['files'][name])) as f:
            np.testing.assert_array_equal(f['ids'],ids)
            x = design(f['bank'],pred,*t)
        check(x.shape==(326,len(ids),6) and np.isfinite(x).all(),'Input design')
        yield key,ids,pred,x


def site_map():
    m = read(checked(prior.BANK/'manifest.json',prior.MANIFEST))
    check(list(m['sites'])==prior.SITES and m['targets']==prior.TARGETS,'Sites')
    return m['sites']


def products(x,y):
    # Direct forecasts enter as errors. Coefficients on signed features sum freely.
    b = x.reshape(len(x),-1).copy()
    b[:215] -= y.ravel()
    b[285:291] -= y.ravel()
    return b@b.T/y.size


def issue(root,index,lock):
    sites = site_map()
    note = read(checked(RAW/'issued.json',ISSUE))
    check(note['names']==NETWORKS and note['sites']==list(sites) and note['study']==964,'Wrong source')
    previous = old.ROOT/str(index)
    archive = read(checked(previous/'issued.json',PINS[index]))
    folder,replay = old.recovered(index,archive['replay'],sites)
    training,pair = replay['allowed'],replay['pair']
    check(pair==list(base.PAIRS[index]) and set(training)==set(sites)-set(pair),'Exclusion')
    with np.load(checked(previous/'fit.npz',archive['files']['fit.npz'])) as f:
        baseline = f['products'][:,:285,:285]
        denom = f['denominators']
        np.testing.assert_array_equal(denom,replay['denom'])
    reader = base.reader()
    grams = []
    for j,site in enumerate(training):
        g = np.zeros((326,326))
        for key,_,_,x in inputs(sites,site,folder,replay,note):
            target = base.targets(reader,training,site,key)
            g += products(x,target)
        g /= len(sites[site])
        np.testing.assert_allclose(g[:285,:285],baseline[j],rtol=0.,atol=2.e-14)
        grams.append(g)
        print('Training',site,pressure(),flush=True)
    grams = np.asarray(grams)
    q = grams/denom[:,None,None]
    weights = np.zeros((len(VARIANTS),326))
    proofs = {}
    for j,(mode,ids) in enumerate(selections()):
        weights[j,ids],proofs[mode] = adapt.profile(q[:,ids,:][:,:,ids],216,mode!='mean')
    dest = root/str(index)
    dest.mkdir()
    with (dest/'fit.npz').open('xb') as f:
        np.savez(f,weights=weights,grams=grams,denom=denom)
    files = {'fit.npz':digest(dest/'fit.npz')}
    total = 0
    for site in pair:
        for key,ids,pred,x in inputs(sites,site,folder,replay,note):
            forecast = (weights@x.reshape(len(x),-1)).reshape(len(weights),len(ids),6)
            values = np.concatenate([[project(a) for a in forecast],pred])
            check(values.shape==(len(NAMES),len(ids),6) and values.min()>=0 and values.max()<=1,
                  'Rank estimates')
            np.testing.assert_allclose(values.mean(1),.5,atol=2.e-12,rtol=0.)
            path = dest/(key+'.npz')
            with path.open('xb') as f:
                np.savez(f,ids=ids,pred=values)
            files[path.name] = digest(path)
            total += len(ids)
        print('Issued',site,pressure(),flush=True)
    return write(dest/'issued.json',dict(study=965,lock=lock,index=index,pair=pair,allowed=training,
                 old=PINS[index],raw=ISSUE,names=NAMES,files=files,cells=total,
                 proofs=proofs,weight=weights[:,285:291].sum(1).tolist()))


def fields(methods):
    check(methods[INDEX:]==NAMES,'Additions')
    names,spec = prior.model.field(methods)
    i,j = spec[:,:2].astype(int).T
    public = np.isin(methods,(*prior.PUBLIC,*prior.CONVENTIONAL))
    k = np.arange(len(names))
    check(len(names)==109215 and (j<INDEX).sum()==94376,'Incomplete field')
    return names,spec,dict(previous=k[j<INDEX],full=k[k!=INDEX],eligible=k[(i!=INDEX)&(j!=INDEX)],
                           single=k[:INDEX],individuals=k[(i==j)&(i!=INDEX)],public=k[public[i]&public[j]])


def decision(results):
    def passes(r):
        return min(r['gain'],min(r['omissions']),*[v['97.5'][0] for v in r['absolute'].values()])>0.
    def verdict(groups):
        positive = [s for s,r in results.items() if all(passes(r[k]) for k in groups)]
        adverse = [s for s,r in results.items() if any(v['97.5'][1]<0 for k in groups
                   for v in r[k]['absolute'].values())]
        pairs = [p for p in base.PAIRS if set(p)<=set(positive)]
        return dict(sites=positive,adverse=adverse,pairs=pairs,qualifies=bool(pairs) and not adverse)
    return dict(**verdict(REQUIRED[:2]),attribution=verdict(REQUIRED))


def compare(panel,site_id,labels,groups,historical,sampled):
    point = panel.mean(0)
    n = len(panel)
    plan = {d:ceiling.counts(n,site_id,d) for d in ceiling.DRAWS}
    def against(j,ids,reference):
        best = ids[point[ids].argmin()]
        rank = 1+int((point[ids]<point[j]).sum())
        return base.contrast(panel[:,j],labels[best],rank,len(ids),*reference,plan)
    def benchmark(ids):
        b,o,_,r = ceiling.rivals(np.ascontiguousarray(panel[:,ids]),site_id,sampled,ceiling.DRAWS)
        return b,o,r
    def add(before,ids):
        b,o,r = benchmark(ids)
        return min(before[0],b),np.minimum(before[1],o),{k:np.minimum(before[2][k],v) for k,v in r.items()}
    previous = benchmark(groups['previous'])
    eligible = add(previous,np.setdiff1d(groups['eligible'],groups['previous']))
    full = add(eligible,np.setdiff1d(groups['full'],groups['eligible']))
    cache = dict(previous=previous,eligible=eligible,full=full)
    rows = {k:against(INDEX,ids,cache[k] if k in cache else benchmark(ids)) for k,ids in groups.items()}
    for k in ['adaptive_joint','repeat960',*NAMES[1:]]:
        rows[k] = base.fixed(panel[:,INDEX],panel[:,labels.index(k)],k,plan)
    path = ceiling.ROOT/'analysis'/(prior.SITES[site_id]+'.npz')
    with np.load(checked(path,historical['file'])) as f:
        draws = {d:f[str(d)] for d in ceiling.DRAWS}
    rows['historical'] = base.contrast(panel[:,INDEX],historical['winner'],None,236215,
                       historical['best'],historical['omitted'],draws,plan)
    for k in NAMES:
        rows['previous/'+k] = against(labels.index(k),groups['previous'],previous)
    for k in [*NETWORKS[:-1],'twins959/single','twins959/full']:
        rows['raw/'+k] = base.fixed(panel[:,INDEX+18],panel[:,labels.index(k)],k,plan)
    return rows


def preflight(root,lock,pins,sites):
    total = 0
    for i,(pair,pin) in enumerate(zip(base.PAIRS,pins,strict=True)):
        folder = root/str(i)
        receipt = read(checked(folder/'issued.json',pin))
        check(receipt['lock']==lock and receipt['study']==965 and receipt['pair']==list(pair)
              and receipt['names']==NAMES and receipt['raw']==ISSUE and receipt['old']==PINS[i]
              and set(receipt['allowed'])==set(sites)-set(pair),'Fold receipt')
        check(set(receipt['files'])=={'fit.npz'}|{k+'.npz' for s in pair for k in sites[s]},'Roster')
        for path,sha in receipt['files'].items():
            checked(folder/path,sha)
        total += receipt['cells']
    check(total==107323,'Incomplete folds')
    return earlier.preflight('40ff5b384106d4b5ceaafa0198de963c87550146a0c8d72b2f3a6e568fcb3db5',
                          '3ab3fcdd5a6a7417be98c926632fc788b03a8f417f276d894c2824c7ba434bb4',PINS,sites)


def score(root,lock,pins):
    sites = site_map()
    methods = preflight(root,lock,pins,sites)
    previous = json.loads(gzip.decompress(checked(old.ROOT/'scores/comparisons.json.gz',PREVIOUS).read_bytes()))
    check(methods==previous['methods'] and [methods[i] for i in ANCHOR]==list(adapt.ANCHOR),'Original methods')
    methods += NAMES
    names,spec,groups = fields(methods)
    sampled = prior.load_module(old.ROOT/'fast.py',prior.FAST).sampled
    with gzip.open(checked(ceiling.ROOT/'analysis/bounds.json.gz',base.EARLIER)) as f:
        stress = json.load(f)['sites']
    reader = base.reader()
    dest = root/'scores'
    dest.mkdir()
    results,files,markers,ranks = {},{},{},{}
    for i,(site,people) in enumerate(sites.items()):
        panel = np.empty((len(people),len(names)))
        marker = np.zeros((6,len(names)))
        for j,(key,pin) in enumerate(people.items()):
            path = str(i//2)+'/'+key+'.npz'
            with np.load(checked(prior.BANK/'inputs'/(key+'.npz'),pin)) as raw:
                ids = raw['ids']
            parts = []
            for folder in (base.ROOT,old.old.ROOT,old.source.states.ROOT,old.ROOT,root):
                with np.load(folder/path) as f:
                    np.testing.assert_array_equal(ids,f['ids'])
                    parts.append(f['pred'])
            truth = base.targets(reader,prior.SITES,site,key)
            loss = prior.model.losses(np.concatenate(parts),truth,spec)
            panel[j] = loss.mean(0)
            marker += loss/len(people)
        original = np.load(checked(old.ROOT/'scores'/(site+'.npy'),previous['participant'][site]))
        np.testing.assert_allclose(panel[:,groups['previous']],original,atol=2.e-14,rtol=0.)
        path = dest/(site+'.npy')
        with path.open('xb') as f:
            np.save(f,panel)
        files[path.name] = digest(path)
        row = compare(panel,i,names,groups,stress[site],sampled)
        results[site] = row
        focus = ['adaptive_joint','repeat960',NAMES[1],NAMES[2],NAMES[6],NAMES[8],row['previous']['winner']]
        markers[site] = {k:(marker[:,names.index(k)]-marker[:,INDEX]).tolist() for k in focus}
        avg = panel.mean(0)
        ranks[site] = {k:[v,1+int((avg[:len(methods)]<v).sum()),1+int((avg<v).sum())]
                       for k,v in zip(methods,avg[:len(methods)],strict=True)}
        print(site,{k:round(row[k]['percent'],6) for k in [*REQUIRED,'public','adaptive_joint',
              'repeat960','raw/mixtures964/natural','raw/twins959/single']},pressure(),flush=True)
    table = dest/'summary.csv'
    with table.open('x') as out:
        writer = csv.writer(out,lineterminator='\n')
        writer.writerow(['site','comparison','rival','rank','count','mse','rival_mse','gain_pct',
                         'worst_omission_pct','draws','low_pct','high_pct'])
        for site,rows in results.items():
            for k,r in rows.items():
                for size in ceiling.DRAWS:
                    writer.writerow([site,k,r['winner'],r['rank'],r['rivals'],r['loss'],r['rival'],
                                     r['percent'],min(r['omissions']),size,*r['intervals'][size]['97.5']])
    files[table.name] = digest(table)
    record = dict(study=965,lock=lock,pairs=pins,previous=PREVIOUS,issue=ISSUE,
                  decision=decision(results),sites=results,methods=methods,individuals=ranks,
                  files=files,markers=markers,targets=prior.TARGETS)
    path = dest/'summary.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(record,allow_nan=False).encode(),mtime=0))
    return digest(path)


if __name__=='__main__':
    root = Path(sys.argv[1])
    checked(prior.REPO/'docs/systems_protein_mixtures_score_plan.md',PLAN)
    for row in (root/'program.sha256').read_text().splitlines():
        pin,name = row.split('  ')
        checked(root/'repo'/name,pin)
        checked(prior.REPO/name,pin)
    lock = digest(root/'program.sha256')
    print(score(root,lock,sys.argv[3:]) if sys.argv[2]=='score' else issue(root,int(sys.argv[2]),lock))
