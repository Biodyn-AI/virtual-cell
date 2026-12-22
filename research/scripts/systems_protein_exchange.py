"""Study 962. Exchange disjoint 128-cell reference panels on the same historical queries."""
from pathlib import Path
import sys

import numpy as np
import torch

from scripts import systems_protein_twins as twins
from scripts.five_expected_rank_run import checked, check, digest, read, write, percentile


prior = twins.prior
SOURCE = prior.BASE/'2026-12-19-systems-protein-twins'
ISSUE = '3ab3fcdd5a6a7417be98c926632fc788b03a8f417f276d894c2824c7ba434bb4'
PLAN = '896df93cbe9f7c25305f4e8745633983fb3bbc3a2422c774c0a370346219c39d'
MODELS = (*twins.FITS,'initial')
MEASURES = ['risk','midpoint','disagreement','A','B']
MARKERS = ['average',*prior.TARGETS]


def panels(x,y,ids):
    """The other reference sample must be absent even from visible-count scaling."""
    check(x.shape==(len(ids),5) and y.shape==(256,6) and len(ids)>=384 and
          len(np.unique(ids))==len(ids),'Invalid or duplicate cells')
    arms = []
    for j in [0,128]:
        v = torch.tensor(np.vstack([x[j:j+128],x[256:]]),dtype=torch.float32)
        arms.append((twins.features(v[None])[0],y[j:j+128]))
    return arms


def inputs(site,people,reader,manifest):
    cells,arms = [],[]
    for key,pin in people.items():
        record = manifest['sources'][site][key]
        path,x,ids,a,q = reader.positions(prior.BANK,key,record)
        with np.load(checked(prior.BANK/'inputs'/(key+'.npz'),pin)) as archive:
            for rows,label,visible in [(a,'reference_ids','x'),(q,'ids','query')]:
                np.testing.assert_array_equal(ids[rows],archive[label])
                np.testing.assert_array_equal(x[rows],archive[visible])
            # Decode only B. The rest of the outcomes remain outside the inference process.
            b = reader.selected(path.parent.parent/'outcomes'/path.name,record['outcomes'],
                                ids[128:],q[:128]-128)
            rows = np.r_[a,q]
            arms.append(panels(x[rows],np.vstack([archive['y'],b]),ids[rows]))
            cells.append(ids[q[128:]])
    return np.concatenate(cells),np.cumsum(list(map(len,cells))),list(zip(*arms,strict=True))


@torch.no_grad()
def forecasts(arm,ends,networks):
    features,ref = zip(*arm,strict=True)
    visible = torch.nn.utils.rnn.pad_sequence(features,batch_first=True)
    labels = torch.tensor(np.stack(ref),dtype=torch.float32)
    lengths = np.diff(np.r_[0,ends])
    def projected(rank):
        return np.vstack([twins.project(p[:n]) for p,n in zip(rank.numpy(),lengths,strict=True)])
    initial,predictions = [],[]
    for mode in twins.FITS:
        fits = []
        for seed in twins.SEEDS:
            final,start = networks[mode,seed](visible,labels,torch.from_numpy(lengths))
            fits.append(projected(final))
            if mode=='full':
                initial.append(projected(start))
        predictions.append(np.mean(fits,axis=0))
    return np.stack([*predictions,np.mean(initial,axis=0)])


def issue(root,manifest,reader,lock):
    source = read(checked(SOURCE/'issued.json',ISSUE))
    check(source['lock']==twins.program(SOURCE),'Changed 959 code')
    networks = {}
    for mode in twins.FITS:
        for seed in twins.SEEDS:
            name = f'weights{seed}_{mode}.npz'
            net = twins.Twins().eval()
            with np.load(checked(SOURCE/name,source['files'][name])) as f:
                net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
            networks[mode,seed] = net
    files = {}
    total = 0
    for site,people in manifest['sites'].items():
        ids,ends,arms = inputs(site,people,reader,manifest)
        pred = np.stack([forecasts(arm,ends,networks) for arm in arms],axis=1)
        check(pred.shape==(4,2,len(ids),6) and np.isfinite(pred).all(),'Predictions')
        for person in np.split(pred,ends[:-1],axis=2):
            np.testing.assert_allclose(person.mean(2),.5,atol=2.e-12,rtol=0.)
        path = root/(site+'.npz')
        with path.open('xb') as f:
            np.savez(f,pred=pred,ids=ids,ends=ends)
        files[path.name] = digest(path)
        total += len(ids)
        print(site,len(ids),flush=True)
    check(total==107323-128*140,'Missing queries')
    print(write(root/'issued.json',dict(plan=PLAN,source=ISSUE,lock=lock,files=files,
                                        models=MODELS,queries=total)),flush=True)


def components(forecasts,truth):
    a,b = forecasts[:,0],forecasts[:,1]
    ra,rb = (a-truth)**2,(b-truth)**2
    risk = (ra+rb)/2
    midpoint = ((a+b)/2-truth)**2
    spread = ((a-b)/2)**2
    np.testing.assert_allclose(risk,midpoint+spread,atol=1.e-14,rtol=1.e-13)
    per_marker = np.stack([risk,midpoint,spread,ra,rb],axis=1).mean(2)
    return np.concatenate([per_marker.mean(-1,keepdims=True),per_marker],axis=-1)


def weights(indices):
    n = indices.shape[1]
    w = np.zeros((len(indices),n))
    np.add.at(w,(np.arange(len(indices))[:,None],indices),1)
    return w/n


def summary(values,w):
    def gain(loss):
        improvement = loss[...,1]-loss[...,0]
        check(np.all(loss[...,1]>0),'Undefined percent')
        return np.stack([improvement,100*improvement/loss[...,1]],axis=-1)
    avg = values.mean(0)
    leave = (values.sum(0)-values)/(len(values)-1)
    record = dict(mean=avg.tolist(),gain=gain(avg).tolist(),omit=gain(leave).tolist())
    p = np.array([.025,.0125,.003125])
    ci = np.quantile(gain(w@values),np.stack([p,1-p],axis=1),axis=0)
    record.update(zip(['95','97.5','99.375'],ci.tolist(),strict=True))
    return record


def supported(summary):
    return summary['97.5'][0][0]>0 and min(x[0] for x in summary['omit'])>0


def score(root,manifest,reader,lock,pin):
    issued = read(checked(root/'issued.json',pin))
    check(issued['lock']==lock and issued['plan']==PLAN and issued['source']==ISSUE,'Changed issue')
    sites = {}
    for i,(site,people) in enumerate(manifest['sites'].items()):
        path = root/(site+'.npz')
        with np.load(checked(path,issued['files'][path.name])) as f:
            rows = np.split(f['pred'],f['ends'][:-1],axis=2)
            cells = np.split(f['ids'],f['ends'][:-1])
        outcomes = []
        for key,p,ids in zip(people,rows,cells,strict=True):
            with np.load(checked(prior.BANK/'inputs'/(key+'.npz'),people[key])) as f:
                np.testing.assert_array_equal(ids,f['ids'][128:])
            target = percentile(reader.read_targets(site,key)[128:])
            outcomes.append(components(p,target))
        values = np.stack(outcomes)
        n = len(people)
        w = weights(np.random.default_rng(96200+i).integers(n,size=(65536,n)))
        sites[site] = {model:{metric:{marker:summary(values[:,[0,j],k,l],w)
                for l,marker in enumerate(MARKERS)} for k,metric in enumerate(MEASURES)}
                for j,model in enumerate(MODELS) if j}
        print(site,[round(sites[site]['single'][m]['average']['gain'][1],4)
                    for m in MEASURES],flush=True)
    passed = {m:all(supported(s['single'][m]['average']) for s in sites.values())
              for m in ['disagreement','risk']}
    print(write(root/'scores.json',dict(study=962,issue=pin,passed=passed,sites=sites)))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output = Path(sys.argv[1])
    checked(prior.REPO/'docs/systems_protein_exchange_plan.md',PLAN)
    lock = digest(Path(__file__))
    store = read(checked(prior.BANK/'manifest.json',prior.MANIFEST))
    check(list(store['sites'])==prior.SITES and store['targets']==prior.TARGETS,'Changed manifest')
    reader = prior.load_module(prior.BANK/'read_targets.py',prior.READER)
    if sys.argv[2]=='issue':
        issue(output,store,reader,lock)
    else:
        score(output,store,reader,lock,sys.argv[2])
