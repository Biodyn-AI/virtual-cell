"""Select a single p53 rule using only target measurements at or before 720 minutes."""
import argparse
import json
from pathlib import Path
import numpy as np
from repeat_p53_feedback import scales
from repeat_p53_nuclear import score_groups
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def strongest_interval(group_error, index, seed=7202):
    # Groups are fields at Harvard and dose strata in Minnesota. These are conditional intervals.
    rng=np.random.default_rng(seed)
    n=len(group_error)
    if n==3:
        selections=np.stack(np.meshgrid(*([np.arange(3)]*3)),axis=-1).reshape(-1,3)
    else:
        selections=rng.integers(n,size=(10000,n))
    samples=group_error[selections].mean(axis=1)
    others=np.arange(samples.shape[1])!=index
    gain=samples[:,others].min(axis=1)-samples[:,index]
    return np.percentile(gain,[2.5,97.5]).tolist()


def select(archive, output):
    site_info={}
    methods=None
    for site in ("harvard","minnesota"):
        early=archive/(site+"_early.npz"); fitted=archive/(site+"_conventional.npz")
        with np.load(early,allow_pickle=False) as data, np.load(fitted,allow_pickle=False) as bank:
            if not np.array_equal(data["ids"],bank["ids"]):raise ValueError("Prediction rows reordered")
            names=bank["names"].tolist()
            if methods is not None and names!=methods:raise ValueError("Historical rosters differ")
            methods=names
            by_cut=[]
            for length in (11,13,15,16):
                y=data["early"][:,length+2]
                raw=np.abs(bank[f"n{length}"]-y[:,None])
                groups, grouped=score_groups(raw/scales(data["early"][:,:length])[:,None],data["field"],data["cell"])
                by_cut.append(grouped)
            by_cut=np.stack(by_cut)
            site_info[site]=dict(groups=groups.tolist(), grouped=by_cut.mean(axis=0),
                                 cutoff_mean=by_cut.mean(axis=1).tolist(),packet=digest(early),bank=digest(fitted))
    mean=np.asarray([s["grouped"].mean(axis=0) for s in site_info.values()])
    # A model is nominated only from registered variants that encode the periodic prior.
    candidates=[i for i,n in enumerate(methods) if n in ("pooled_oscillator","oscillator_innovation","oscillator_ensemble") or n.startswith("blend_")]
    excess=mean/mean.min(axis=1)[:,None]-1
    nominated=min(candidates,key=lambda i:(excess[:,i].max(),excess[:,i].mean(),methods[i]))
    for j,(site,s) in enumerate(site_info.items()):
        group_matrix=s["grouped"]
        s["normalized_mae"]=dict(zip(methods,mean[j].tolist()))
        s["interval_best_minus_nominee"]=strongest_interval(group_matrix,nominated)
        s["earlier_grouped_errors"]=group_matrix.tolist()
        del s["grouped"]
    save_json(output,dict(nominee=methods[nominated],candidate_roster=[methods[i] for i in candidates],names=methods,
          selection="Minimize worse-site relative excess over best historical method. Then average excess, then name.",
          history_lengths=[11,13,15,16],last_evaluated_minute=720,sites=site_info))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("archive",type=Path);cli.add_argument("output",type=Path)
    args=cli.parse_args();select(args.archive,args.output)
