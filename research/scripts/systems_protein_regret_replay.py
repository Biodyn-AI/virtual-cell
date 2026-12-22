"""Study 855. Replay two reference-only systems using no query answers."""
import sys
import numpy as np
import torch

from scripts import five_expected_rank_run as prior
from scripts import repeat_five_ordinal as ordinal
from scripts import repeat_five_schedule as schedule
from scripts import systems_protein_regret as model
from scripts.five_expected_rank_run import check, checked, digest, pressure, read, write
from scripts.repeat_five_categorical import predict
from scripts.repeat_five_continuous import Extended
from scripts.repeat_five_horizon import TIMES, folds, partitions
from scripts.repeat_five_reconcile import reconcile
from scripts.repeat_percentile_projection import project

ROOT=prior.BASE/'2026-12-19-systems-protein-regret'
PLAN='docs/systems_protein_regret_plan.md'
PLAN_PIN='cbdd6860bf6f876e1ad9245717472f577325d179783a1abbedefd5d5f7e30fc9'


def build(densities,states):
    check(densities.shape==(6,len(states[0]),6,16) and states.shape==(6,len(states[0]),64),
          'Unexpected checkpoint shape')
    bits=states@model.BITS
    paired=np.stack([project(reconcile(a,b)[0]) for a,b in zip(densities,bits,strict=True)])
    centers=(np.arange(16)+.5)/16.
    means=densities@centers
    variances=densities[3]@(centers**2)-means[3]**2
    ordinal_estimates=np.stack([project(row) for row in means])
    threshold=np.stack([project(.5+.5*(q-q.mean(0))) for q in bits])
    return np.concatenate([paired,ordinal_estimates,threshold]),variances


def moments(x,estimates,state,variance,truth):
    check(truth.shape==(32,6) and np.isfinite(truth).all(),'Invalid held targets')
    z=model.features(x,estimates,state,variance)
    residual=truth-estimates[3]
    def cross(errors):
        terms=np.concatenate([z,errors[:,:,None]],axis=2).transpose(1,0,2).copy()
        return terms.transpose(0,2,1)@terms/len(truth)
    base=(estimates-truth).transpose(2,0,1).copy()
    return cross(residual),cross(np.roll(residual,1,axis=0)),base@base.transpose(0,2,1)/len(truth)


@torch.no_grad()
def validation(ranks,binary,x,y,held):
    def average(nets,fn):
        a,b=[fn(net,x,y)[held] for net in nets]
        return (a+b)*.5
    p=ordinal.balance(average(ranks,schedule.ordinal))
    states=average(binary,schedule.threshold).softmax(-1)
    return p.numpy(),states.numpy()


def fold_inputs(x,y,order):
    check(order.shape==(len(x),128) and torch.all(order.sort(1).values==torch.arange(128)),
          'Invalid reference index')
    rows=torch.arange(len(x))[:,None]
    return x[rows,order],y[rows,order[:,:96]]


def authenticated(pin):
    checked(prior.REPO/PLAN,PLAN_PIN)
    for line in checked(ROOT/'features.sha256',pin).read_text().splitlines():
        sha,key=line.split('  ',1)
        checked(ROOT/key,sha)
    for key,sha in read(ROOT/'features.json').items():
        checked(prior.REPO/key,sha)
    manifest=read(checked(prior.BANK/'manifest.json',prior.MANIFEST))
    check(list(manifest['sites'])==prior.SITES and manifest['targets']==prior.TARGETS
          and tuple(k for pair in model.PAIRS for k in pair)==tuple(prior.SITES),'Historical mismatch')
    return manifest['sites']


def cohort(people):
    x,y,queries,ids=[],[],[],[]
    for person,pin in people.items():
        with np.load(checked(prior.BANK/'inputs'/(person+'.npz'),pin)) as archive:
            ids.append(archive['ids'])
            check(len(np.unique(np.r_[ids[-1],archive['reference_ids']]))==len(ids[-1])+128,
                  'Overlapping measured and query cells')
            x.append(archive['x'])
            y.append(archive['y'])
            queries.append(archive['query'])
    return torch.as_tensor(np.stack(x),dtype=torch.double),torch.as_tensor(np.stack(y),dtype=torch.double),queries,ids


def restore(reader,records,constructor):
    result={t:[] for t in TIMES}
    for ref in records:
        path=checked(reader(ref['name']),ref['sha'])
        states=torch.load(path,map_location='cpu',weights_only=True)
        for t in TIMES:
            network=constructor()
            network.load_state_dict(states[t])
            result[t].append(network.double().eval())
    check(len(records)==2,'Wrong start count')
    return result


def held(site,x,y,a,b,read_a,read_b):
    n=len(x)
    order=partitions(n)
    np.testing.assert_array_equal(order,np.load(checked(read_a(a['partition']),a['sha'])))
    expected=torch.arange(128).expand(n,128)
    check(torch.equal(order[:4,:,96:].transpose(0,1).reshape(n,128).sort(1).values,expected),
          'Incomplete first partition')
    grams=[np.zeros((6,81,81)),np.zeros((6,81,81)),np.zeros((6,18,18))]
    peak=0.
    count=0
    for fold,(train,valid) in enumerate(folds(n)):
        row=a['validation'][fold]
        alt=b['validation'][fold]
        check(train.tolist()==row['train']==alt['train'] and valid.tolist()==row['held']==alt['held'],
              'Validation participant mismatch')
        ranks=restore(read_a,row['networks'],ordinal.Ordinal)
        binary=restore(read_b,alt['networks'],Extended)
        for k,perm in enumerate(order[:4]):
            wx,wy=fold_inputs(x,y,perm)
            corrupt=y.clone()
            corrupt[torch.arange(n)[:,None],perm[:,96:]]=float('nan')
            check(torch.equal(wy,fold_inputs(x,corrupt,perm)[1]),'Withheld count in support')
            pred=[validation(ranks[t],binary[t],wx,wy,valid) for t in TIMES]
            probability,state=map(np.stack,zip(*pred,strict=True))
            truth=schedule.labels(y[valid[:,None],perm[valid,96:]])
            scores=[]
            for j,person in enumerate(valid):
                estimates,var=build(probability[:,j],state[:,j])
                scores.append(estimates[:6])
                arrays=moments(wx[person,96:].numpy(),estimates,state[3,j],var,truth[j])
                for total,block in zip(grams,arrays,strict=True):
                    total+=block
                count+=1
            recovered=schedule.errors(np.stack(scores,axis=1),truth)
            peak=max(peak,float(abs(recovered-row['scores'][k]).max()))
            check(peak<2.e-12,'Held reference errors changed')
        print('Replayed',site,fold,peak,pressure(),flush=True)
    check(count==4*n,'Missing reference observations')
    return [g/count for g in grams],peak


@torch.no_grad()
def query_predictions(x,y,queries,a,b,read_a,read_b):
    panels=[torch.as_tensor(np.vstack((row.numpy(),query)),dtype=torch.double)
            for row,query in zip(x,queries,strict=True)]
    ranks=restore(read_a,a['complete'],ordinal.Ordinal)
    binary=restore(read_b,b['complete'],Extended)
    distributions=[]
    states=[]
    for t in TIMES:
        rank_values=[ordinal.estimate(net,panels,y)[0] for net in ranks[t]]
        binary_values=[predict(net,panels,y,2)[0] for net in binary[t]]
        distributions.append([ordinal.balance(((u+v)*.5)[None])[0].numpy()
                              for u,v in zip(*rank_values,strict=True)])
        states.append([((u+v)*.5).softmax(-1).numpy() for u,v in zip(*binary_values,strict=True)])
    for p,s in zip(zip(*distributions,strict=True),zip(*states,strict=True),strict=True):
        estimates,variance=build(np.stack(p),np.stack(s))
        yield estimates,s[3],variance


def issue(pin):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sites=authenticated(pin)
    refs=prior.release('schedule','predicted')
    other=prior.release('horizon','predicted')
    a=read(refs('learned.json'))
    b=read(other('learned.json'))
    check(a['inputs']==b['inputs']==prior.MANIFEST and TIMES==model.TIMES,'Incompatible checkpoints')
    folder=ROOT/'features'
    folder.mkdir()
    stats={}
    checks={}
    cells=0
    for site,people in sites.items():
        pressure()
        aa=a['records'][site]
        bb=b['records'][site]
        x,y,queries,ids=cohort(people)
        blocks,gap=held(site,x,y,aa,bb,refs,other)
        path=folder/(site+'_grams.npz')
        with path.open('xb') as f:
            np.savez(f,gram=blocks[0],rotated=blocks[1],directions=blocks[2])
        ref_gap=0.
        stats[site]={}
        estimates=query_predictions(x,y,queries,aa,bb,refs,other)
        for key,(scores,state,variance),order in zip(people,estimates,ids,strict=True):
            with np.load(refs('direct/'+key+'.npz')) as direct:
                np.testing.assert_array_equal(order,direct['ids'])
                np.testing.assert_array_equal(direct['names'],schedule.DIRECT)
                mix=np.tensordot(aa['weights'],scores[:6],axes=1)
                ref_gap=max(ref_gap,float(abs(direct['p']-mix).max()))
                check(ref_gap<2.e-12,'Direct rank reconstruction mismatch')
            member=folder/(key+'.npz')
            with member.open('xb') as out:
                np.savez(out,p=scores,state=state,variance=variance,ids=order)
            stats[site][key]=digest(member)
            cells+=len(order)
        checks[site]=dict(held=gap,direct=ref_gap,grams=digest(path))
        print('Replayed site',site,checks[site],cells,pressure(),flush=True)
    check(cells==107323,'Incomplete queries')
    return write(ROOT/'replay.json',dict(study=855,feature_lock=pin,sites=stats,checks=checks,cells=cells))


if __name__=='__main__':
    print('Issued replay',issue(sys.argv[1]),flush=True)
