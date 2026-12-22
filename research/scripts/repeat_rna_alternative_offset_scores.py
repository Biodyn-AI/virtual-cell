"""Score fixed physical, recent-fraction and ordinary log-ratio offsets on matched RNA forecasts."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scripts.repeat_rna_alternative_offsets import SITES, verified_data, digest, starting_values
from scripts.repeat_sequence_pretrained_offsets import bootstrap_weights, chromosome_means, estimate, DRAWS, SEED

MODELS = ("ridge", "tabdpt_mean", "tabdpt_median")
ANCHORS = ("direct", "carry", "ordinary", "physical")
PAIRS = (("carry","physical"), ("ordinary","physical"), ("direct","physical"), ("direct","carry"), ("direct","ordinary"))


def contrasts(point, boot):
    comparisons = {}
    for j, model in enumerate(MODELS):
        comparison={}
        for reference,candidate in PAIRS:
            a,b = ANCHORS.index(reference), ANCHORS.index(candidate)
            comparison[candidate+"_vs_"+reference] = estimate(point[j,a]-point[j,b], boot[:,j,a]-boot[:,j,b])
        comparisons[model] = dict(mae=dict(zip(ANCHORS,point[j].tolist())),contrasts=comparison)
    return comparisons


def load(analyses, site):
    from scripts.repeat_sequence_pretrained_offsets import receiving_counts

    saved, release = verified_data(analyses / "2026-12-14-rna-alternative-offsets" / site,
                                   analyses.parent / "backups/2026-12-06-repeat-study")
    note=json.loads((saved/"numerical.json").read_text())
    assert digest(saved/"issued.npz")==note["bank"]
    with np.load(saved/"issued.npz") as bank:
        ids, available, names = bank["genes"],bank["available"],bank["names"].tolist()
        values=bank["values"][:,[names.index(m+"/"+a) for m in MODELS for a in ANCHORS]]
    # Raw offsets share the signed input rows. Verify that carry and physical match
    # their already-registered stand-alone forecasts before reporting this diagnostic.
    bare=[]
    for fold in (0,1):
        with np.load(saved/"inputs"/f"context_{fold}.npz") as c:
            bare.append((c["ids"],np.column_stack([starting_values(c["q"],"carry"),starting_values(c["q"],"ordinary"),c["anchor"]])))
    bare_ids=np.concatenate([b[0] for b in bare]);ix=np.argsort(bare_ids)
    np.testing.assert_equal(bare_ids[ix],ids)
    bare=np.concatenate([b[1] for b in bare])[ix]
    orig,_=verified_data(analyses/"2026-12-14-rna-sequence-clock"/site,analyses.parent/"backups/2026-12-06-repeat-study")
    with np.load(orig/"issued.npz") as registered:
        np.testing.assert_equal(registered["genes"],ids)
        for j,anchor in ((0,"carry"),(2,"physical")):
            np.testing.assert_equal(bare[:,j],registered["values"][:,registered["names"].tolist().index(anchor)])
    chrom,total,deep,checksum = receiving_counts(analyses,site,ids)
    measured=total[:,1]>0
    truth=np.divide(total[:,0],total[:,1],out=np.zeros(len(ids)),where=measured)
    errors=np.abs(values-truth[:,None])
    return chrom,errors,np.abs(bare-truth[:,None]),{"all":measured,"published_sequence":measured&available,"higher_early_depth":measured&deep},dict(issue=release,native=checksum)


def vienna_depth_sensitivity(analyses):
    """Cross the two early forecasts with two late count depths on the exact same cultures and genes."""
    from scripts.repeat_sequence_pretrained_offsets import receiving_counts

    banks = {}
    for site in ("Vienna", "Vienna_deeper"):
        saved,_ = verified_data(analyses/"2026-12-14-rna-alternative-offsets"/site,
                                analyses.parent/"backups/2026-12-06-repeat-study")
        with np.load(saved/"issued.npz") as bank:
            names=bank["names"].tolist()
            ix=[names.index(m+"/"+a) for m in MODELS for a in ANCHORS]
            banks[site]=bank["genes"],bank["values"][:,ix]
    old = set(banks["Vienna"][0].tolist())
    assert old <= set(banks["Vienna_deeper"][0].tolist())
    summaries={}
    for source,(ids,predictions) in banks.items():
        for outcome in ("Vienna","Vienna_deeper"):
            chrom,counts,_,_=receiving_counts(analyses,outcome,sorted(old))
            ordered = {g:i for i,g in enumerate(ids)}
            take=[ordered[g] for g in sorted(old)]
            sets={"shared":(chrom,counts,predictions[take])}
            if source==outcome=="Vienna_deeper":
                extra=np.array([i for i,g in enumerate(ids) if g not in old])
                chrom2,counts2,_,_=receiving_counts(analyses,outcome,ids[extra])
                sets["deep_only"]=(chrom2,counts2,predictions[extra])
            for group,(ch,cnt,forecast) in sets.items():
                measured=cnt[:,1]>0; ch=ch[measured]; cnt=cnt[measured]; forecast=forecast[measured]
                errors=abs(forecast-(cnt[:,0]/cnt[:,1])[:,None])
                blocks=np.unique(ch);boot=chromosome_means(ch,errors,blocks,bootstrap_weights(blocks))
                summaries[source+"/"+outcome+"/"+group]=dict(genes=len(ch),chromosomes=len(blocks),
                    **contrasts(errors.mean(0).reshape(len(MODELS),len(ANCHORS)),boot.reshape(len(boot),len(MODELS),len(ANCHORS))))
    return summaries


def score(analyses):
    all_sites={}; site_results={};provenance={}
    for site in SITES:
        chrom,errors,bare,masks,provenance[site]=load(analyses,site)
        site_results[site]={}
        for label,use in masks.items():
            arrays=chrom[use],errors[use];blocks=np.unique(arrays[0])
            all_sites.setdefault(label,{})[site]=arrays
            boot=chromosome_means(*arrays,blocks,bootstrap_weights(blocks))
            point=arrays[1].mean(0).reshape(len(MODELS),len(ANCHORS))
            bare_mean=bare[use].mean(0);bare_boot=chromosome_means(chrom[use],bare[use],blocks,bootstrap_weights(blocks))
            bare_results=dict(mae=dict(zip(("carry","ordinary","physical"),bare_mean.tolist())),contrasts={
                "physical_vs_"+ref:estimate(bare_mean[j]-bare_mean[2],bare_boot[:,j]-bare_boot[:,2])
                for j,ref in enumerate(("carry","ordinary"))})
            site_results[site][label]=dict(genes=int(use.sum()),chromosomes=len(blocks),offset_alone=bare_results,
                **contrasts(point,boot.reshape(len(boot),len(MODELS),len(ANCHORS))))
    joint={}
    for label,panels in all_sites.items():
        joint[label]={}
        for vienna in ("Vienna_deeper","Vienna"):
            labs=("Kyoto","Bethesda",vienna)
            blocks=np.unique(np.concatenate([panels[s][0] for s in labs]));weights=bootstrap_weights(blocks)
            # Joint genomic resampling keeps shared-gene dependence, then gives the three laboratories equal weight.
            boot=np.stack([chromosome_means(*panels[s],blocks,weights) for s in labs],axis=1)
            boot=boot[np.isfinite(boot).all((1,2))].reshape(-1,len(labs),len(MODELS),len(ANCHORS))
            point=np.array([panels[s][1].mean(axis=0) for s in labs]).reshape(len(labs),len(MODELS),len(ANCHORS))
            pooled=contrasts(point.mean(0),boot.mean(1));simultaneous={};deviations=[];bounds={}
            for ref in ("carry","ordinary"):
                gain=point[:,:,ANCHORS.index(ref)]-point[:,:,ANCHORS.index("physical")]
                draws=boot[:,:,:,ANCHORS.index(ref)]-boot[:,:,:,ANCHORS.index("physical")]
                scale=draws.std(axis=0,ddof=1)
                dev=np.divide(draws-gain,scale,out=np.zeros_like(draws),where=scale>0)
                deviations.append(np.abs(dev).max((1,2)));bounds[ref]=(gain,scale)
                critical=np.quantile(deviations[-1],.95)
                simultaneous[ref]={s:{m:[float(gain[i,j]-critical*scale[i,j]),float(gain[i,j]+critical*scale[i,j])]
                                      for j,m in enumerate(MODELS)} for i,s in enumerate(labs)}
            common_cutoff=np.quantile(np.maximum.reduce(deviations),.95)
            both={ref:{s:{m:[float(g[i,j]-common_cutoff*sd[i,j]),float(g[i,j]+common_cutoff*sd[i,j])]
                          for j,m in enumerate(MODELS)} for i,s in enumerate(labs)} for ref,(g,sd) in bounds.items()}
            joint[label][vienna]=dict(equal_lab=pooled,simultaneous_nine_physical_gain_intervals=simultaneous,
                                      simultaneous_eighteen_both_alternatives=both,
                                      labs=labs,valid_chromosome_draws=len(boot))
    return dict(sites=site_results,across_labs=joint,vienna_crossed_depth=vienna_depth_sensitivity(analyses),issue_and_native=provenance,draws=DRAWS,seed=SEED,
                design="Retrospective fixed alternative offsets with immutable original direct and physical forecasts.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analyses",type=Path);parser.add_argument("output",type=Path)
    args=parser.parse_args();sys.path.insert(0,str(args.analyses.parent/"backups/2026-12-06-repeat-study"))
    args.output.write_bytes(gzip.compress((json.dumps(score(args.analyses),indent=2,allow_nan=False)+"\n").encode(),mtime=0))
