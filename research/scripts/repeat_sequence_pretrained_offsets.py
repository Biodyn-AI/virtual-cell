"""Measure the physical-offset effect in matched pretrained RNA forecasts from three labs."""
import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

PANELS = {
    "Kyoto": ("2026-12-14-kyoto-two-clock-transfer", "Kyoto"),
    "Bethesda": ("2026-12-14-two-clock-transfer", "Bethesda"),
    "Vienna": ("2026-12-14-vienna-two-clock-transfer", "Vienna"),
    "Vienna_deeper": ("2026-12-14-vienna-two-clock-transfer-deeper", "Vienna"),
}
SEED = 20261214
DRAWS = 8192


def compare_modes(losses):
    """Last axis contains the direct columns followed by residuals in identical order."""
    direct, residual = np.split(losses, 2, axis=-1)
    paired = direct - residual
    return paired, paired.mean(axis=-1), direct.min(axis=-1) - residual.min(axis=-1)


def chromosome_means(chrom, losses, blocks, multiplicities):
    """Reconstruct gene-weighted mean losses for every draw of whole chromosomes."""
    labels = np.searchsorted(blocks, chrom)
    np.testing.assert_equal(blocks[labels], chrom)
    sums = np.zeros((len(blocks), losses.shape[1]))
    np.add.at(sums, labels, losses)
    counts = multiplicities @ np.bincount(labels, minlength=len(blocks))
    with np.errstate(invalid="ignore"):
        return (multiplicities @ sums) / counts[:, None]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def receiving_counts(analyses, site, ids):
    """Align the hash-verified pooled late counts and early chromosome/depth fields to a given gene order."""
    folder, label = PANELS[site]
    basis = analyses / folder
    if site == "Kyoto":
        native = analyses / "2026-12-14-rna-independent-chase-qualification/receiving/kyoto_6h.npz"
        checksum = json.loads((analyses / "2026-12-14-kyoto-evaluation/scores.json").read_text())["native"]
    else:
        native = basis / "held/counts.npz"
        checksum = json.loads((basis / "held/scores.json").read_text())["counts"]
    assert digest(native) == checksum
    with np.load(native) as counts:
        order = {g:i for i,g in enumerate(counts["genes"])}
        total = counts["counts"][[order[g] for g in ids]].sum(axis=1)
    with np.load(basis / f"{label}.npz") as early:
        order = {g:i for i,g in enumerate(early["genes"])}
        ix = [order[g] for g in ids]
        chrom = early["chrom"][ix]
        deep = early["deeper"][ix]
    return chrom, total, deep, checksum


def read_panel(analyses, site):
    issue = analyses / "2026-12-14-rna-sequence-pretrained" / site
    release = json.loads((issue / "recovery.json").read_text())
    saved = Path(release["snapshot"]) / "data"
    assert digest(saved / "release.sha256") == release["release"]
    numerical = json.loads((saved / "numerical.json").read_text())
    assert digest(saved / "issued.npz") == numerical["sha256"]
    with np.load(saved / "issued.npz") as bank:
        ids = bank["genes"]
        available = bank["available"]
        names = bank["names"].tolist()
        pairs = sorted((n.split("/")[1], n.split("/")[-1]) for n in names if "/direct/" in n)
        assert len(pairs) == 6 and len(set(pairs)) == 6 and len(names) == 12
        ordered = [names.index(f"saluki/{model}/{mode}/{summary}") for mode in ("direct", "residual")
                   for model, summary in pairs]
        forecasts = bank["values"][:, ordered]
    chrom, total, deep, checksum = receiving_counts(analyses, site, ids)
    masks = {"all": total[:,1] > 0, "published_sequence": available & (total[:,1] > 0),
             "higher_early_depth": deep & (total[:,1] > 0)}
    truth = np.divide(total[:,0],total[:,1],out=np.zeros(len(ids)),where=total[:,1]>0)
    return (chrom, np.abs(forecasts - truth[:,None])), masks, ["/".join(p) for p in pairs], {
        "signed_bank":release["release"], "native_counts":checksum, "issued":len(ids)}


def bootstrap_weights(blocks):
    return np.random.default_rng(SEED).multinomial(len(blocks),np.full(len(blocks),1/len(blocks)),DRAWS)


def estimate(point, draws):
    return {"gain":float(point), "interval":np.quantile(draws,[.025,.975]).tolist()}


def summaries(point, draws, keys):
    paired, average, best = compare_modes(point)
    bootstrap_pairs, bootstrap_avg, bootstrap_best = compare_modes(draws)
    n = len(keys)
    summaries = {}
    for j,key in enumerate(keys):
        summaries[key] = dict(direct_mae=float(point[j]), residual_mae=float(point[n+j]),
                              **estimate(paired[j],bootstrap_pairs[:,j]))
    return {"matched":summaries, "equal_weight_mean_of_paired_losses":estimate(average,bootstrap_avg),
            "best_family":dict(best_direct=keys[np.argmin(point[:n])],best_residual=keys[np.argmin(point[n:])],
                               direct_mae=float(min(point[:n])),residual_mae=float(min(point[n:])),
                               **estimate(best,bootstrap_best))}


def joint_summary(panels, names, keys):
    # A shared chromosome multiplicity retains cross-lab dependence among genes on the same chromosome.
    blocks=np.unique(np.concatenate([panels[s][0] for s in names]))
    draws=bootstrap_weights(blocks)
    sample=np.stack([chromosome_means(*panels[s],blocks,draws) for s in names],axis=1)
    sample=sample[np.isfinite(sample).all(axis=(1,2))]
    points=np.array([panels[s][1].mean(axis=0) for s in names])
    matched, average, best=compare_modes(points)
    _, sampled_average, sampled_best=compare_modes(sample)
    between={}
    for i,j in itertools.combinations(range(len(names)),2):
        between[names[i]+" minus "+names[j]]=estimate(average[i]-average[j],sampled_average[:,i]-sampled_average[:,j])
    # Simultaneous two-sided intervals cover all six matched contrasts at all three labs.
    # Shared draws preserve the covariance among summaries, labs and chromosomes.
    sampled_matched=compare_modes(sample)[0]
    scale=sampled_matched.std(axis=0,ddof=1)
    standardized=np.divide(sampled_matched-matched,scale,out=np.zeros_like(sampled_matched),where=scale>0)
    cutoff=float(np.quantile(np.max(np.abs(standardized),axis=(1,2)),.95))
    simultaneous={name:{key:[float(matched[i,j]-cutoff*scale[i,j]),float(matched[i,j]+cutoff*scale[i,j])]
                        for j,key in enumerate(keys)} for i,name in enumerate(names)}
    return {"labs":names,"usable_draws":len(sample),"equal_lab_common_method":summaries(points.mean(axis=0),sample.mean(axis=1),keys),
            "different_best_methods_allowed_per_lab":estimate(best.mean(),sampled_best.mean(axis=1)),
            "lab_counts_favoring_offset":dict(zip(keys,(matched>0).sum(axis=0).tolist())),
            "simultaneous_18_paired_intervals":simultaneous, "simultaneous_cutoff":cutoff,
            "between_lab_average_effect_differences":between}


def analyze(analyses):
    all_sites={}; site_summaries={}; provenance={}
    for site in PANELS:
        (chrom,losses),masks,keys,provenance[site]=read_panel(analyses,site)
        site_summaries[site]={}
        for panel,use in masks.items():
            arrays=chrom[use],losses[use]
            all_sites.setdefault(panel,{})[site]=arrays
            blocks=np.unique(arrays[0]);boot=chromosome_means(*arrays,blocks,bootstrap_weights(blocks))
            assert np.isfinite(boot).all()
            site_summaries[site][panel]=dict(genes=int(use.sum()),chromosomes=len(blocks),
                **summaries(arrays[1].mean(0),boot,keys))
    pooled={}
    for panel,values in all_sites.items():
        pooled[panel]={vienna:joint_summary(values,["Kyoto","Bethesda",vienna],keys)
                       for vienna in ("Vienna_deeper","Vienna")}
    return dict(design="Retrospective fixed forecasts; positive means lower MAE with physical residual training.",
                draws=DRAWS,seed=SEED,sites=site_summaries,equal_weight_three_labs=pooled,provenance=provenance)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analyses",type=Path);parser.add_argument("output",type=Path)
    args=parser.parse_args()
    summary=analyze(args.analyses)
    args.output.write_bytes(gzip.compress((json.dumps(summary,indent=2,allow_nan=False)+"\n").encode(),mtime=0))
