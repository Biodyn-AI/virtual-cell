"""970. Penalize disagreements in the direction of protein corrections across training sites."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_protein_mixtures_score as source
from scripts.five_expected_rank_run import checked,check,read,write,digest,pressure


prior,base,ceiling = source.prior,source.base,source.ceiling
PARENT = prior.BASE/'2026-12-19-systems-protein-mixtures-score'
PINS = ["e9a86c8f6da04ee06096773a740a908311151583c5e16355efd9059185731423","3bb271c9e1a288b48a3f2e46e446f1b7e304cf97568b1c2623ea111a9cc52403","50a5e78b57cff5cc17e6a946089556c49169860a3a0f1764de54558647aa41d0"]
LOCK = 'c85fdf0c48a7ef7ac7ff7e4bf1d9e57fac7e26f15b8044c5c5d0ce0f00839a1e'
PLAN = 'cc3275f04d3c2fbc24317d013395c8b889a3cee70c004ee62f7b0df0bdad114a'
MODES = ('gradient','ridge','quarter','four','identity','prior_only','no_terms')
NAMES = ['gradient970']+['gradient970/'+key for key in MODES[1:]]
REQUIRED = ['full','previous',NAMES[1],NAMES[5]]
INDEX = 270
PENALTY = .035


def transform(mode):
    """Fixed anchor plus differences between direct forecasts and that anchor."""
    check(mode in MODES,'Unknown loss')
    a = np.zeros(326)
    a[source.ANCHOR] = .25
    direct = list(range(215))
    signed = list(range(215,285))
    if mode!='prior_only':
        for term in (0,3,5):  # shifted full forecast, peer-only estimate and visible-only prior
            direct.append(285+term)
            if mode!='no_terms':
                signed.extend(range(291+5*term,296+5*term))
    t = np.eye(326)[:,direct+signed]
    t[:,:len(direct)] -= a[:,None]
    return a,t


def solve(h,b,multiplier,identity):
    """Whiten each site's gradient deviation with the mean objective curvature."""
    q = h.mean(0)+PENALTY*np.eye(h.shape[1])
    rhs = b.mean(0)
    difference = h-h.mean(0)
    offset = b-rhs
    if not identity:
        root = np.linalg.cholesky(q)
        difference = np.linalg.solve(root,difference)
        offset = np.linalg.solve(root,offset.T).T
    operator = q+multiplier*np.mean(difference.transpose(0,2,1)@difference,axis=0)
    direction = rhs+multiplier*np.mean((difference.transpose(0,2,1)@offset[:,:,None])[:,:,0],axis=0)
    return np.linalg.solve(operator,-direction)


def fit(gram,denom):
    check(gram.shape==(4,326,326) and denom.shape==(4,) and denom.min()>0,'Training design')
    q = gram/denom[:,None,None]
    weights = []
    diagnostics = {}
    for mode in MODES:
        a,t = transform(mode)
        h = t.T@q@t
        b = t.T@(q@a).T
        w = solve(h,b.T,dict(ridge=0.,quarter=.25,four=4.).get(mode,1.),mode=='identity')
        packed = a+t@w
        np.testing.assert_allclose(packed[:215].sum()+packed[285:291].sum(),1.,rtol=0.,atol=2.e-12)
        weights.append(packed)
        g = (h@w)+b.T
        centered = g-g.mean(0)
        metric = h.mean(0)+PENALTY*np.eye(len(w))
        dispersion = np.mean(np.sum(centered*np.linalg.solve(metric,centered.T).T,axis=1))
        diagnostics[mode] = dict(dispersion=float(dispersion),risk=(packed@(q@packed).T).tolist())
    return np.stack(weights),diagnostics


def parent(index):
    folder = PARENT/str(index)
    r = read(checked(folder/'issued.json',PINS[index]))
    old = read(checked(source.old.ROOT/str(index)/'issued.json',source.PINS[index]))
    pair = list(base.PAIRS[index])
    check(r['lock']==LOCK and r['old']==source.PINS[index] and r['raw']==source.ISSUE and r['pair']==pair
          and r['names']==source.NAMES and set(r['allowed'])==set(prior.SITES)-set(pair),'Split')
    return folder,r,old


def issue(root,index,lock):
    previous,r,old = parent(index)
    sites = source.site_map()
    raw = read(checked(source.RAW/'issued.json',source.ISSUE))
    folder,replay = source.old.recovered(index,old['replay'],sites)
    check(r['allowed']==replay['allowed'] and replay['pair']==r['pair'],'Mismatched sites')
    with np.load(checked(previous/'fit.npz',r['files']['fit.npz'])) as f:
        weights,proof = fit(f['grams'],f['denom'])
    dest = root/str(index)
    dest.mkdir()
    with (dest/'weights.npy').open('xb') as f:
        np.save(f,weights)
    files = {'weights.npy':digest(dest/'weights.npy')}
    cells = 0
    for site in r['pair']:
        for key,ids,_,x in source.inputs(sites,site,folder,replay,raw):
            value = (weights@x.reshape(326,-1)).reshape(7,len(ids),6)
            pred = np.stack([source.project(v) for v in value])
            np.testing.assert_allclose(pred.mean(1),.5,atol=2.e-12,rtol=0.)
            path = dest/(key+'.npz')
            with path.open('xb') as f:
                np.savez(f,pred=pred,ids=ids)
            files[path.name] = digest(path)
            cells += len(ids)
        print(site,pressure(),flush=True)
    return write(dest/'issued.json',dict(study=970,pair=r['pair'],allowed=r['allowed'],parent=PINS[index],
                                     lock=lock,files=files,cells=cells,names=NAMES,diagnostics=proof))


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


def fields(methods):
    labels,spec = prior.model.field(methods)
    i,j = spec[:,:2].astype(int).T
    public = np.isin(methods,(*prior.PUBLIC,*prior.CONVENTIONAL))
    k = np.arange(len(labels))
    check(methods[270:]==NAMES and (j<270).sum()==109215 and len(labels)==114955,'Field')
    return labels,spec,dict(previous=k[j<INDEX],full=k[k!=INDEX],eligible=k[(i!=INDEX)&(j!=INDEX)],
                            single=k[:INDEX],individuals=k[(i==j)&(i!=INDEX)],public=k[public[i]&public[j]])


def evaluate(panel,site_id,labels,groups,historical,sampled):
    point = panel.mean(0)
    plan = {d:ceiling.counts(len(panel),site_id,d) for d in ceiling.DRAWS}
    def contrast(j,columns,contest):
        best = columns[point[columns].argmin()]
        rank = 1+int((point[columns]<point[j]).sum())
        return base.contrast(panel[:,j],labels[best],rank,len(columns),*contest,plan)
    def assess(ids):
        b,o,_,r = ceiling.rivals(np.ascontiguousarray(panel[:,ids]),site_id,sampled,ceiling.DRAWS)
        return b,o,r
    def merge(before,ids):
        b,o,r = assess(ids)
        return min(before[0],b),np.minimum(before[1],o),{k:np.minimum(before[2][k],v) for k,v in r.items()}
    previous = assess(groups['previous'])
    eligible = merge(previous,np.setdiff1d(groups['eligible'],groups['previous']))
    full = merge(eligible,np.setdiff1d(groups['full'],groups['eligible']))
    cache = dict(previous=previous,eligible=eligible,full=full)
    rows = {k:contrast(INDEX,ids,cache[k] if k in cache else assess(ids)) for k,ids in groups.items()}
    for k in ['adaptive_joint','repeat960','population965',*NAMES[1:]]:
        rows[k] = base.fixed(panel[:,INDEX],panel[:,labels.index(k)],k,plan)
    path = ceiling.ROOT/'analysis'/(prior.SITES[site_id]+'.npz')
    with np.load(checked(path,historical['file'])) as f:
        draws = {d:f[str(d)] for d in ceiling.DRAWS}
    rows['historical'] = base.contrast(panel[:,INDEX],historical['winner'],None,236215,
                       historical['best'],historical['omitted'],draws,plan)
    for k in NAMES:
        rows['previous/'+k] = contrast(labels.index(k),groups['previous'],previous)
    return rows


def score(root,lock,previous,pins):
    sites = source.site_map()
    for i,(pair,pin) in enumerate(zip(base.PAIRS,pins,strict=True)):
        folder = root/str(i)
        note = read(checked(folder/'issued.json',pin))
        check(note['pair']==list(pair) and note['names']==NAMES and note['lock']==lock
              and set(note['allowed'])==set(sites)-set(pair) and note['parent']==PINS[i],'Wrong fold')
        check(set(note['files'])=={'weights.npy'}|{k+'.npz' for s in pair for k in sites[s]},'Roster')
        for path,sha in note['files'].items():
            checked(folder/path,sha)
    before = json.loads(gzip.decompress(checked(PARENT/'scores/summary.json.gz',previous).read_bytes()))
    check(before['pairs']==PINS and before['lock']==LOCK and before['issue']==source.ISSUE,'Earlier field')
    methods = before['methods']+NAMES
    names,spec,groups = fields(methods)
    sampled = prior.load_module(source.old.ROOT/'fast.py',prior.FAST).sampled
    with gzip.open(checked(ceiling.ROOT/'analysis/bounds.json.gz',base.EARLIER)) as f:
        stress = json.load(f)['sites']
    reader = base.reader()
    dest = root/'scores'
    dest.mkdir()
    results,files = {},{}
    for i,(site,people) in enumerate(sites.items()):
        panel = np.empty((len(people),len(names)))
        for j,(key,pin) in enumerate(people.items()):
            path = str(i//2)+'/'+key+'.npz'
            with np.load(checked(prior.BANK/'inputs'/(key+'.npz'),pin)) as raw:
                ids = raw['ids']
            parts = []
            for folder in (base.ROOT,source.old.old.ROOT,source.old.source.states.ROOT,source.old.ROOT,PARENT,root):
                with np.load(folder/path) as f:
                    np.testing.assert_array_equal(ids,f['ids'])
                    parts.append(f['pred'])
            truth = base.targets(reader,prior.SITES,site,key)
            panel[j] = prior.model.losses(np.concatenate(parts),truth,spec).mean(0)
        original = np.load(checked(PARENT/'scores'/(site+'.npy'),before['files'][site+'.npy']))
        np.testing.assert_allclose(panel[:,groups['previous']],original,atol=2.e-14,rtol=0.)
        path = dest/(site+'.npy')
        with path.open('xb') as f:
            np.save(f,panel)
        files[path.name] = digest(path)
        row = evaluate(panel,i,names,groups,stress[site],sampled)
        results[site] = row
        print(site,{k:round(row[k]['percent'],6) for k in [*REQUIRED,'public','adaptive_joint',
              'repeat960','population965']},pressure(),flush=True)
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
    record = dict(study=970,lock=lock,pairs=pins,previous=previous,parents=PINS,
                  decision=decision(results),sites=results,methods=methods,files=files)
    path = dest/'summary.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(record,allow_nan=False).encode(),mtime=0))
    return digest(path)


if __name__=='__main__':
    root = Path(sys.argv[1])
    checked(prior.REPO/'docs/systems_protein_gradients_plan.md',PLAN)
    for row in (root/'program.sha256').read_text().splitlines():
        pin,name = row.split('  ')
        checked(root/'repo'/name,pin)
        checked(prior.REPO/name,pin)
    lock = digest(root/'program.sha256')
    print(score(root,lock,sys.argv[3],sys.argv[4:]) if sys.argv[2]=='score' else issue(root,int(sys.argv[2]),lock))
