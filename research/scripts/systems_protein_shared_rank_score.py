"""Study 1037. Compare ten predictions with the signed 1031 participant losses."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_protein_coalitions_score as old
from scripts.five_expected_rank_run import checked, check, digest, read

PLAN = 'b16f41f1b43786079b35bcdaceaa8903d5d7ddd5d67d429b81ccc3973012f706'
PREVIOUS = 'fb106a10bb3251afbf6b85c9f7115af2683295d63ada735c9d95d7d81f3a5fff'
NAMES = ['shared1037']+['shared1037/'+name for name in
         ('joint','independent','half','double','reverse','displaced','tight','wide','plug')]
DIRECT = 'joint_vs_independent'


def validate(packet,roster,n):
    ids,ends,p = (packet[k] for k in ('ids','ends','pred'))
    check(np.array_equal(ids,roster['ids']) and np.array_equal(ends,roster['ends']),'Cell order')
    check(ends.shape==(n,) and ends.dtype.kind in 'iu' and ends[-1]==len(ids)
          and np.all(np.diff(np.r_[0,ends])>0),'Participant offsets')
    check(p.shape==(10,len(ids),6) and np.isfinite(p).all() and p.min()>=-1.e-9
          and p.max()<=1.+1.e-9,'Predictions')
    for block in np.split(p,ends[:-1],axis=1):
        check(abs(block.mean(1)-.5).max()<1.e-6,'Uncentered ranks')


def losses(p,truth,names):
    """Keep nominee first, then controls and only control-control mixtures."""
    labels,spec = old.prior.model.field(names[1:])
    spec[:,:2] += 1
    all_specs = np.vstack([[0.,0.,1.],spec])
    return [names[0],*labels],old.prior.model.losses(p.astype(float),truth,all_specs).mean(0)


def evaluate(panel,labels,public,new,methods,index,stress,sampled,sizes=old.ceiling.DRAWS):
    counts = {n:old.ceiling.counts(len(panel),index,n) for n in sizes}
    def contest(a):
        b,o,_,r = old.ceiling.rivals(a,index,sampled,sizes)
        return b,o,r
    def compare(cost,points,keys,summary):
        rank = 1+int(np.sum(points<cost.mean()))
        return old.base.contrast(cost,keys[points.argmin()],rank,len(points),*summary,counts)
    before = contest(panel)
    controls = contest(new[:,1:])
    full = (min(before[0],controls[0]),np.minimum(before[1],controls[1]),
            {d:np.minimum(before[2][d],controls[2][d]) for d in sizes})
    a,b = panel.mean(0),new[:,1:].mean(0)
    cost = new[:,0]
    rows = dict(full=compare(cost,np.r_[a,b],labels+methods[1:],full),
                previous=compare(cost,a,labels,before),
                public=compare(cost,a[public],[labels[i] for i in public],contest(panel[:,public])),
                controls=compare(cost,b,methods[1:],controls))
    rows['historical'] = old.base.contrast(cost,stress['winner'],None,236215,stress['best'],
                                           stress['omitted'],stress['draws'],counts)
    for k in ('coalitions1031','orderflow991'):
        rows[k] = old.base.fixed(cost,panel[:,labels.index(k)],k,counts)
    for j,k in enumerate(methods[:10]):
        rows['previous/'+k] = compare(new[:,j],a,labels,before)
        if j:
            rows[k] = old.base.fixed(cost,new[:,j],k,counts)
    rows[DIRECT] = old.base.fixed(new[:,1],new[:,2],methods[2],counts)
    return rows


def decision(sites):
    def passes(row):
        return min(row['gain'],min(row['omissions']),*[ci['97.5'][0] for ci in row['absolute'].values()])>0
    def verdict(keys):
        wins = [s for s,g in sites.items() if all(passes(g[k]) for k in keys)]
        fails = [s for s,g in sites.items() if any(ci['97.5'][1]<0 for k in keys
                                                   for ci in g[k]['absolute'].values())]
        pairs = [p for p in old.base.PAIRS if set(p)<=set(wins)]
        return dict(sites=wins,adverse=fails,pairs=pairs,qualifies=bool(pairs) and not fails)
    primary = ('full','previous')
    return dict(**verdict(primary),attribution=verdict((*primary,'orderflow991',NAMES[6],DIRECT)))


def authenticate(root,previous,prior_pin,issue_pin,lock,assessment):
    """Authenticate all six forecast packets before any target reader is opened."""
    repo = old.prior.REPO
    for folder,path,pin in [(root,'frozen.sha256',lock),(root/'assessment','SHA256SUMS',assessment)]:
        for line in checked(folder/path,pin).read_text().splitlines():
            h,name = line.split('  ',1)
            checked(folder/name,h)
            checked(repo/name.removeprefix('repo/'),h)
    checked(repo/'docs/systems_protein_shared_rank_plan.md',PLAN)
    receipt = read(checked(root/'issued.json',issue_pin))
    sites = old.source.site_map()
    roster = {s+'.npz' for s in sites}
    check(receipt['study']==1037 and receipt['plan']==PLAN and receipt['lock']==lock and
          receipt['anchor']==old.m.CENTER and receipt['prior']==old.prior.MANIFEST and
          receipt['names']==NAMES and set(receipt['files'])==roster,'1037 receipt')
    earlier = read(checked(repo/'results/systems_protein_coalitions_issued.json',PREVIOUS))
    data = json.loads(gzip.decompress(checked(previous/'summary.json.gz',prior_pin).read_bytes()))
    checked(repo/'results/systems_protein_coalitions_scores.json.gz',prior_pin)
    checked(repo/'results/systems_protein_shared_rank_issued.json',issue_pin)
    check(data['study']==1031 and data['issue']==PREVIOUS and data['lock']==earlier['lock']
          and list(sites)==earlier['sites'] and len(data['methods'])==383,'1031 receipt')
    profiles = old.prior.BASE/'2026-12-19-systems-protein-coalitions/profiles'
    index = read(checked(profiles/'issued.json',earlier['profiles']))
    check(index['source']==old.prior.MANIFEST and set(index['files'])==roster,'Profiles')
    stress = json.loads(gzip.decompress(checked(old.ceiling.ROOT/'analysis/bounds.json.gz',
                                                old.base.EARLIER).read_bytes()))['sites']
    packets = {}
    for site,people in sites.items():
        name = site+'.npz'
        with np.load(checked(profiles/name,index['files'][name])) as ids, \
             np.load(checked(root/name,receipt['files'][name])) as f:
            validate(f,ids,len(people))
            packets[site] = f['ends'],f['pred']
        info = stress[site]
        with np.load(checked(old.ceiling.ROOT/'analysis'/name,info['file'])) as f:
            info['draws'] = {d:f[str(d)] for d in old.ceiling.DRAWS}
    check(sum(len(p) for p in sites.values())==140 and
          sum(int(q[0][-1]) for q in packets.values())==107323,'Incomplete population')
    return sites,packets,data,stress


def score(root,previous,prior_pin,issue_pin,lock,assessment):
    sites,packets,data,stress = authenticate(root,previous,prior_pin,issue_pin,lock,assessment)
    labels,_,groups = old.fields(data['methods'])
    check(len(labels)==219842 and len(groups['public'])==590,'1031 comparison groups')
    sampled = old.prior.load_module(old.source.old.ROOT/'fast.py',old.prior.FAST).sampled
    dest = root/'scores'
    dest.mkdir()
    reader = old.base.reader()
    results,files = {},{}
    for i,(site,people) in enumerate(sites.items()):
        name = site+'.npy'
        panel = np.load(checked(previous/name,data['files'][name]))
        check(panel.shape==(len(people),219842) and np.isfinite(panel).all(),'Previous panel')
        ends,pred = packets[site]
        new = np.empty((len(people),118))
        start = 0
        for j,(key,stop) in enumerate(zip(people,ends,strict=True)):
            y = old.base.targets(reader,old.prior.SITES,site,key)
            check(y.shape==(stop-start,6),'Target order')
            methods,new[j] = losses(pred[:,start:stop],y,NAMES)
            start = stop
        check(np.isfinite(new).all(),'New losses')
        with (dest/name).open('xb') as f:
            np.save(f,new)
        files[name] = digest(dest/name)
        result = evaluate(panel,labels,groups['public'],new,methods,i,stress[site],sampled)
        results[site] = result
        print(site,{k:round(result[k]['percent'],6) for k in ('full','previous','public','orderflow991',DIRECT)},flush=True)
    record = dict(study=1037,plan=PLAN,issue=issue_pin,previous=prior_pin,lock=lock,
                  assessment=assessment,methods=methods,files=files,sites=results,
                  decision=decision(results),screen_only=True)
    path = dest/'summary.json.gz'
    with path.open('xb') as out:
        out.write(gzip.compress(json.dumps(record,allow_nan=False).encode(),mtime=0))
    print(digest(path),flush=True)


if __name__=='__main__':
    score(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
