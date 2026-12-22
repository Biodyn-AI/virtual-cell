"""Transfer the sealed donor-agreement triage rule to two hpES10 cell states."""
import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import tempfile

import numpy as np

from competitive_confidence import panel
from competitive_crispri import dump,load


def digest(path):return sha256(path.read_bytes()).hexdigest()


def freeze(model,donors,out):
    with tempfile.TemporaryDirectory() as folder:
        temp=Path(folder)/'panel.json.gz'
        panel(model,donors,temp)
        assigned=load(temp)
    names=sorted(assigned['values'])
    if len(names)!=8 or len(assigned['selected'])!=4:raise ValueError('External task requires a 4/4 split')
    dump(out,dict(model_sha256=digest(model),donors_sha256=digest(donors),targets=names,
                  plan_sha256=digest(Path(__file__).resolve().parents[1]/'docs/competitive_confidence_transport_plan.md'),**assigned))


def contrast(x,high,larger_better=True):
    """Treat the perturbation as the unit, including when `x` already averages both states."""
    x=np.asarray(x,float);high=np.asarray(high,bool)
    if len(x)!=8 or not np.isfinite(x).all() or high.sum()!=4:raise ValueError('Expected eight complete interventions with four selected')
    sign=1. if larger_better else -1.
    observed=sign*(float(x[high].mean())-float(x[~high].mean()))
    null=np.array([sign*(2*x[list(group)].mean()-2*x.mean()) for group in combinations(range(len(x)),4)])
    epsilon=1.e-12
    return dict(higher_confidence=float(x[high].mean()),lower_confidence=float(x[~high].mean()),all=float(x.mean()),
                improvement=observed,permutations=len(null),one_sided_exact_p=float(np.mean(null>=observed-epsilon)),
                two_sided_exact_p=float(np.mean(abs(null)>=abs(observed)-epsilon)))


def score(seal,external,out):
    bank=load(seal);raw=load(external);names=bank['targets'];hi=np.isin(names,bank['selected']);states=raw['states']
    info=raw['forecast'];order=info['targets']
    if names!=sorted(order) or info['selected']!='signed25':raise ValueError('Unmatched external intervention names or H1 forecast')
    output={}
    for method in ('joint','quantitative_liu'):
        observed={};pds=[];error=[]
        for state in ('primed_pooled','naive_pooled'):
            record=states[state];values=record['scores'][method]
            if set(record['targets'])!=set(names):raise ValueError('Incomplete target roster in a state')
            ranks=np.array([values['per_target'][t] for t in names]);mae=np.asarray(values['per_target_mae'])[[record['targets'].index(t) for t in names]]
            if not np.allclose(1+8*(1-ranks),np.rint(1+8*(1-ranks))):raise ValueError('Expected original eight-way candidate pool')
            rank=np.rint(1+8*(1-ranks)).astype(int)
            observed[state]=dict(pds=contrast(ranks,hi),mae=contrast(mae,hi,False),rank_by_target=dict(zip(names,rank.tolist())),
                                 mean_rank_high=float(rank[hi].mean()),mean_rank_low=float(rank[~hi].mean()),
                                 top1_high=int((rank[hi]==1).sum()),top1_low=int((rank[~hi]==1).sum()))
            pds.append(ranks);error.append(mae)
        observed['paired_states']=dict(pds=contrast(np.mean(pds,axis=0),hi),mae=contrast(np.mean(error,axis=0),hi,False))
        output[method]=observed
    dump(out,dict(freeze_sha256=digest(seal),external_sha256=digest(external),targets=names,high=bank['selected'],
                  low=[t for t in names if t not in bank['selected']],h1_overlap=info['h1_overlap'],
                  eligible_pairs=bank['valid_pairs'],outcomes=output,
                  study={s:{k:r[k] for k in ('original_cells','n_common_genes')} for s,r in states.items()}))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);s=cli.add_subparsers(dest='mode',required=True)
    for op,keys in [('freeze',('model','donors','out')),('score',('frozen','external','out'))]:
        sub=s.add_parser(op)
        for k in keys:sub.add_argument(k,type=Path)
    a=cli.parse_args()
    if a.mode=='freeze':freeze(a.model,a.donors,a.out)
    else:score(a.frozen,a.external,a.out)
