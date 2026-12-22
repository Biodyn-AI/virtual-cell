"""Reproduce the original paired donor resampling across all conditional PBMC fits."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.repeat_surface_fusion_cache import SITES
from scripts.repeat_surface_fusion_lean import COMPACT, PROPOSAL as REDUCED
from scripts.repeat_surface_score import envelope, intervals

PROPOSAL = "all_0.001"


def evaluate(candidates, names, rivals, labels, draws=65536):
    """Share the same reselected reference minimum across the new procedures."""
    n = len(candidates)
    weights = np.random.default_rng(201).multinomial(n, np.full(n, 1/n), size=draws)
    mean = rivals.mean(0)
    best = int(mean.argmin())
    sampled = np.full(draws, np.inf)
    for start in range(0, len(labels), 32):
        losses = weights @ rivals[:, start:start+32] / n
        sampled = np.minimum(sampled, losses.min(1))
    summary = {}
    for key, scores in zip(names, candidates.T, strict=True):
        gains = rivals - scores[:, None]
        omitted = (gains.sum(0)-gains) / (n-1)
        delta = sampled - weights @ scores / n
        gain = float(mean[best]-scores.mean())
        summary[key] = dict(donors=n, competitors=len(labels), draws=draws, seed=201,
                            loss=float(scores.mean()), rank=int((mean < scores.mean()).sum()+1),
                            winner=labels[best], rival_loss=float(mean[best]), gain=gain,
                            percent=100*gain/mean[best], **intervals(delta),
                            percent_uncertainty=intervals(100*delta/sampled),
                            leave_one_gain=omitted.min(1).tolist(),
                            donor_gains_vs_point_rival=gains[:, best].tolist())
    return summary


def refit_losses(source, target, train, test, penalty):
    """Unprojected scores upper-bound loss after projection onto the set of valid CDFs."""
    size = source.shape[-1]
    samples = []
    for start in range(0, len(train), 512):
        batch = slice(start, start+512)
        gram = (train[batch] @ source.reshape(len(source),-1)).reshape(-1,size,size)/len(source)
        scores = (test[batch] @ target.reshape(len(target),-1)).reshape(-1,size,size)/len(target)
        left = gram[:, :-1, :-1] + penalty*np.eye(size-1)
        coefficients = np.linalg.solve(left, gram[:, :-1, -1:])[:, :, 0]
        vector = np.column_stack((coefficients, -np.ones(len(coefficients))))
        samples.append(np.einsum("ni,nij,nj->n", vector, scores, vector))
    return np.concatenate(samples)


def refit_check(root, site, rivals, draws=65536):
    """Also resample the development donors, refit, and reselect the rival on receiving donors."""
    def moments(center):
        with np.load(root/f"{center}_moments.npz") as bank:
            keys = bank["columns"].tolist()
            idx = [keys.index(k) for k in COMPACT]+[-1]
            return bank["gram"][:,idx][:,:,idx]

    source = moments(next(s for s in SITES if s != site))
    target = moments(site)
    m, n = len(source), len(target)
    train = np.random.default_rng(202).multinomial(m, np.full(m,1/m), size=draws)
    test = np.random.default_rng(201).multinomial(n, np.full(n,1/n), size=draws)
    losses = refit_losses(source, target, train, test, .001)
    best = np.full(draws, np.inf)
    for start in range(0, rivals.shape[1], 32):
        best = np.minimum(best, (test @ rivals[:,start:start+32] / n).min(1))
    return dict(training_seed=202, receiving_seed=201, donors=[m,n], draws=draws,
                gain_lower_bound_quantiles=intervals(best-losses),
                positive_lower_bound_frequency=float((best > losses).mean()))


def compare(root, site, proposal=PROPOSAL):
    with np.load(root/f"{site}.npz") as baseline, np.load(root/f"{site}_fusion.npz") as packet:
        assert packet["source"] != site
        np.testing.assert_equal(packet["donors"], baseline["donors"])
        donors = packet["donors"].tolist()
        names = packet["names"].tolist()
        methods = baseline["methods"].tolist()
        targets, rivals = packet["scores"], baseline["scores"]
        original = np.delete(baseline["original"], methods.index("panel"))
        assert len(original) == 1711 and methods.index("panel") not in original
        markers = packet["per_marker"]
        gram = baseline["gram"]
        inputs = baseline["names"].tolist()
    if proposal == REDUCED:
        with np.load(root/"lean"/f"{site}_fusion.npz") as lean:
            np.testing.assert_equal(lean["donors"], donors)
            assert lean["source"] != site
            names += lean["names"].tolist()
            targets = np.column_stack((targets, lean["scores"]))
            markers = np.concatenate((markers, lean["per_marker"]), axis=-1)
    full = evaluate(targets, names, rivals, methods)
    comparisons = dict(full=full)
    for label, idx in [("original", original),
                       ("joint", [methods.index("kumo+joint")]),
                       ("multi", [methods.index("kumo+multi")])]:
        comparisons[label] = evaluate(targets, names, rivals[:,idx], [methods[i] for i in idx])
    k = names.index(proposal)
    enlarged = envelope(np.c_[targets, rivals], names+methods, k, detailed=True)
    marker_summary = {}
    for key in ["joint","multi"]:
        a, b = inputs.index("kumo"), inputs.index(key)
        paired = (gram[:,:,a,a]+gram[:,:,b,b]+2*gram[:,:,a,b])/4
        differences = paired-markers[:,:,k]
        counts = np.random.default_rng(201).multinomial(len(donors), np.full(len(donors),1/len(donors)),
                                                      size=65536)
        marker_summary[key] = dict(gains=differences.mean(0).tolist(),
                                   **intervals(counts @ differences/len(donors)))
    return dict(donors=donors, candidates=names, proposal=proposal, scores=targets.tolist(),
                marker_scores=markers.tolist(), comparisons=comparisons,
                proposal_vs_expanded=enlarged, marker_differences=marker_summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--lean", action="store_true")
    args = cli.parse_args()
    studies = {site:compare(args.root, site, REDUCED if args.lean else PROPOSAL) for site in SITES}
    report = dict(exploratory=True, sites=studies, fits=json.loads((args.root/"fits.json").read_bytes()))
    folder = args.root
    if args.lean:
        folder = args.root/"lean"
        report["lean_fits"] = json.loads((folder/"fits.json").read_bytes())
        for site in SITES:
            with np.load(args.root/f"{site}.npz") as baseline:
                studies[site]["source_refit"] = refit_check(args.root, site, baseline["scores"])
    blob = json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    (folder/"scores.json.gz").write_bytes(gzip.compress(blob, mtime=0))
