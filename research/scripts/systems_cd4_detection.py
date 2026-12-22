"""Study 928. Post hoc decomposition of the raw 926 CD4 forecast."""
from pathlib import Path
import gzip
import json
import numpy as np
from scipy.special import ndtr
from scipy.stats import rankdata
import torch

from scripts import systems_cd4_hurdle as model
from scripts import five_expected_rank_run as bank
from scripts.systems_protein_cd8_inputs import SITES, check, checked, read, sha, write, manifest, cohort

HOME = bank.BASE/'2026-12-19-systems-cd4-detection'
ORIGINAL = bank.BASE/'2026-12-19-systems-cd4-hurdle'
SCORED = bank.BASE/'2026-12-19-systems-cd4-hurdle-score'/'scores'
PLAN = 'a346723bb16808e6a40c63163c6181bcb2faa12ddd5026e6670972982db41788'
ISSUED = '871dfd1ce987d47abc68c19c89e5c0e27933cf45657b775e197f2e92bbdb696b'
COMPARISONS = '89034fd0e57db24429f0f8c06652eab4cf7e24a7c72a2920421d2a7c4069c2f1'


def midrank(y):
    return (rankdata(y)-.5)/len(y)


def person(params, y):
    """Average each part over the two frozen networks before squaring."""
    n = len(y)
    check(n and params.shape==(2,n,3) and np.isfinite(params).all(), 'Missing queries')
    check((params[:,:,2]>0).all() and (params[:,:,0]>=0).all() and
          (params[:,:,0]<=1).all() and y.min()>=0, 'Invalid measurements or parameters')
    positive = y>0
    d = positive.astype(float)
    centered = .5*(d-d.mean())
    ordered = np.zeros(n)
    if positive.any():
        ordered[positive] = d.mean()*(midrank(y[positive])-.5)
    truth = midrank(y)
    np.testing.assert_allclose(.5+centered+ordered,truth,atol=2.e-15,rtol=0.)
    # Use the Gaussian comparison matrix once per seed. The two probability
    # factors change jointly for the impossible perfect-detection comparison.
    a,b,raw,oracle = [],[],[],[]
    for p,m,s in params.transpose(0,2,1):
        superiority = ndtr((m[:,None]-m)/np.hypot(s[:,None],s))-.5
        a.append(.5*(p-p.mean()))
        b.append(p*(superiority@p)/n)
        raw.append(.5+a[-1]+b[-1])
        oracle.append(.5+centered+d*(superiority@d)/n)
        # Second calculation evaluates only detected pairs with the original
        # torch formula. Zeros all receive their exact tied midrank.
        direct = np.full(n,(1-d.mean())/2)
        if positive.any():
            u,v = [torch.from_numpy(row[positive][None]) for row in (m,s)]
            wins,_ = model.win(torch.ones_like(u),u,v)
            direct[positive] = 1-d.mean()+d.mean()*wins[0].mean(1).numpy()
        np.testing.assert_allclose(direct,oracle[-1],atol=2.e-13,rtol=0.)
    detection = np.mean(a,axis=0)-centered
    order = np.mean(b,axis=0)-ordered
    raw_loss = np.mean((np.mean(raw,axis=0)-truth)**2)
    oracle_loss = np.mean((np.mean(oracle,axis=0)-truth)**2)
    terms = dict(detection=np.mean(detection**2),order=np.mean(order**2),cross=2*np.mean(detection*order))
    np.testing.assert_allclose(sum(terms.values()),raw_loss,atol=2.e-15,rtol=0.)
    terms.update(raw=raw_loss,oracle=oracle_loss,gain=raw_loss-oracle_loss,positive_fraction=d.mean())
    return np.stack(raw),np.stack(oracle),terms


def stats(records, site_index, sizes=(16384,65536)):
    names = list(records[0])
    table = np.array([[r[k] for k in names] for r in records])
    n = len(table)
    def scaled(values):
        raw = values[:,names.index('raw')]
        check(raw.min()>0, 'Zero denominator')
        return np.column_stack([values,100*values[:,names.index('gain')]/raw])
    columns = names+['percent']
    means = dict(zip(columns,scaled(table.mean(0)[None])[0],strict=True))
    omissions = scaled((table.sum(0)-table)/(n-1))
    limits = {}
    for size in sizes:
        counts = np.random.default_rng([866,site_index,size]).multinomial(n,[1/n]*n,size)
        draws = scaled(counts@table/n)
        q = np.quantile(draws,[.025,.975,.0125,.9875,1/240,239/240],axis=0)
        limits[str(size)] = {name:dict(zip(['95','975','family'],row.reshape(3,2).tolist(),strict=True))
                             for name,row in zip(columns,q.T,strict=True)}
    return dict(people=n,mean=means,limits=limits,
                omissions=dict(zip(columns,omissions.T.tolist(),strict=True)))


@torch.no_grad()
def replay(site, release):
    z,y,ends = model.evaluation(site)
    rows = []
    for seed in model.SEEDS:
        key = f'weights{seed}_0.npz'
        network = model.Ordinal().eval()
        with np.load(checked(ORIGINAL/key, release['files'][key])) as f:
            network.load_state_dict({k:torch.from_numpy(f[k]) for k in network.state_dict()})
        output = network(z,y)
        pieces = [output[i,:length] for i,length in enumerate(np.diff(np.r_[0,ends]))]
        parameters = model.params(torch.cat(pieces)[None].double())
        rows.append(torch.stack(parameters,dim=2)[0].numpy())
    return np.stack(rows),ends


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checked(Path('docs/systems_cd4_detection_plan.md'),PLAN)
    receipt = read(ORIGINAL/'issued.json',ISSUED)
    report = json.loads(gzip.decompress(checked(SCORED/'comparisons.json.gz',COMPARISONS).read_bytes()))
    check(receipt['study']==926 and receipt['lock']==model.program(ORIGINAL)
          and receipt['test']==SITES and receipt['seeds']==list(model.SEEDS), '926 lock')
    check(report['study']==927 and report['issued']==ISSUED and report['plan']==receipt['plan']==model.PLAN,
          '927 linkage')
    reader = bank.load_module(bank.BANK/'read_targets.py',bank.READER).read_targets
    sites,files = {},{}
    for index,(site,keys) in enumerate(manifest().items()):
        pm,ends = replay(site,receipt)
        _,_,visible,_,check_ends,*_ = cohort(site)
        np.testing.assert_array_equal(ends,check_ends)
        name = site+'.npz'
        with np.load(checked(ORIGINAL/name,receipt['files'][name])) as f:
            check(f['names'].tolist()==model.RAW, 'Changed channel order')
            np.testing.assert_equal(ends,f['ends'])
            original = f['pred']
            np.testing.assert_equal(original[:,:2],f['individual'][:,:,-1].T)
            np.testing.assert_equal(original[:,:2].mean(1),original[:,-1])
        archive = np.load(checked(SCORED/(site+'.npy'),report['files'][site]))
        columns = [report['labels'].index(label) for label in model.RAW[:2]+model.RAW[-1:]]
        participants,errors,estimates = [],[],[]
        for key,q,block in zip(keys,visible,np.split(pm,ends[:-1],axis=1),strict=True):
            actual = reader(site,key)
            np.testing.assert_array_equal(actual[:,1],q[:,5])
            raw,oracle,terms = person(block,actual[:,0])
            errors.append(np.r_[np.mean((raw-midrank(actual[:,0]))**2,axis=1),terms['raw']])
            estimates.append(np.column_stack([raw.T,raw.mean(0),oracle.T,oracle.mean(0)]))
            participants.append(terms)
        values = np.vstack(estimates)
        archived = original[:,[0,1,-1]]
        np.testing.assert_allclose(values[:,:3],archived,atol=2.e-12,rtol=0.)
        np.testing.assert_allclose(errors,archive[:,columns],atol=2.e-13,rtol=0.)
        result = stats(participants,index)
        np.testing.assert_allclose(result['mean']['raw'],report['sites'][site]['raw_full']['loss'],
                                   atol=2.e-13,rtol=0.)
        result.update(cells=len(values),max_seed_rank_error=float(abs(values[:,:3]-archived).max()),
                      max_score_error=float(abs(np.asarray(errors)-archive[:,columns]).max()))
        sites[site] = result
        # Only diagnostics and query-derived estimates are saved, without cell IDs.
        with (HOME/name).open('xb') as f:
            np.savez(f,params=pm,ends=ends,values=values,metrics=list(participants[0]),
                     participants=[list(p.values()) for p in participants])
        files[name] = sha(HOME/name)
        print(site,result['mean'],result['max_score_error'],flush=True)
    check(sum(v['people'] for v in sites.values())==140 and sum(v['cells'] for v in sites.values())==107323,
          'Incomplete coverage')
    record = dict(study=928,post_hoc=True,oracle_uses_query_outcomes=True,plan=PLAN,issued=ISSUED,
                  comparisons=COMPARISONS,source=sha(Path(__file__)),files=files,sites=sites)
    print('Saved',write(HOME/'diagnosis.json',record),flush=True)


if __name__=='__main__':
    run()
