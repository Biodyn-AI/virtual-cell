"""Forecast knockdown-induced RNA from donor profiles, signed edges, or paired pilots."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from competitive_pluripotent_inputs import nour
from ucla_npc_score import digest


def signed_edges(edges, targets, genes):
    # A knockdown reverses the direction of transcriptional regulation.
    target_rows = {t: i for i, t in enumerate(targets)}
    gene_cols = {g: i for i, g in enumerate(genes)}
    positive = np.zeros((len(targets), len(genes)), dtype=bool)
    negative = np.zeros_like(positive)
    for regulator, gene, sign in edges:
        if regulator in target_rows and gene in gene_cols:
            (positive if sign > 0 else negative)[target_rows[regulator], gene_cols[gene]] = True
    return negative.astype(float) - positive


def edge_records(tsv):
    with tsv.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            up, down = (row[k] == "True" for k in ("consensus_stimulation", "consensus_inhibition"))
            if "CollecTRI" in row["sources"].split(";") and up != down:
                yield row["source_genesymbol"], row["target_genesymbol"], (1 if up else -1)


def lad_gain(x, y):
    """Nonnegative, zero-intercept least absolute deviations via a weighted median."""
    valid = x != 0
    if not np.any(valid):
        return 0.
    xv, yv = x[valid], y[valid]
    ratios = yv / xv
    order = np.argsort(ratios)
    weights = np.abs(xv[order]).cumsum()
    return max(0., float(ratios[order[np.searchsorted(weights, .5 * weights[-1])]]))


def center_donor(x, center):
    return np.nan_to_num(x - center, nan=0.)


def normalized(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def shape_features(xtrain, ytrain, query, edges):
    finite = np.isfinite(xtrain).any(axis=0)
    center = np.zeros(xtrain.shape[1])
    center[finite] = np.nanmedian(xtrain[:, finite], axis=0)
    x, q = center_donor(xtrain, center), center_donor(query, center)
    noise = np.maximum(.04, np.median(np.abs(x), axis=0))
    # Hon variability reflects which transcripts can move on this assay scale.
    scale = np.median(np.abs(ytrain), axis=0)
    sparse = np.sign(q) * np.maximum(abs(q)/noise - 1, 0) * scale
    train_direction, query_direction = normalized(x), normalized(q)
    gram = train_direction @ train_direction.T
    weights = np.linalg.solve(gram + np.eye(len(x)), train_direction @ query_direction.T).T
    latent = weights @ (ytrain - np.median(ytrain, axis=0))
    return np.stack([sparse, edges * scale, latent])


def fit_and_predict(xtrain, ytrain, training_edges, xquery, query_edges):
    # Every calibration row is predicted without its own target's Hon signature.
    calibration = np.empty((3, *ytrain.shape))
    for t in range(len(ytrain)):
        keep = np.arange(len(ytrain)) != t
        calibration[:, t] = shape_features(xtrain[keep], ytrain[keep], xtrain[t:t+1],
                                           training_edges[t:t+1])[:, 0]
    weights = np.zeros(3)
    residual = ytrain.copy()
    for _ in range(8):
        for i, feature in enumerate(calibration):
            residual += weights[i] * feature
            weights[i] = lad_gain(feature, residual)
            residual -= weights[i] * feature
    separate = np.array([lad_gain(f, ytrain) for f in calibration])
    features = shape_features(xtrain, ytrain, xquery, query_edges)
    finite = np.isfinite(xtrain).any(axis=0)
    med = np.zeros(xtrain.shape[1])
    med[finite] = np.nanmedian(xtrain[:, finite], axis=0)
    direct = center_donor(xquery, med) * lad_gain(center_donor(xtrain, med), ytrain)
    out = dict(regulated_transfer=.5 * np.einsum('f,ftg->tg', weights, features),
               kolf_linear=.5*direct, kolf_sparse=.5*separate[0]*features[0],
               signed_regulon=.5*separate[1]*features[1], kolf_ridge=.5*separate[2]*features[2],
               training_median=np.broadcast_to(np.median(ytrain,axis=0), xquery.shape),
               unchanged=np.zeros_like(xquery))
    return out, weights, separate


def reliability_weights(cross, power):
    return np.clip(np.divide(cross, power, out=np.zeros_like(cross), where=power > 0), 0, 1)


def paired_forecasts(pilots, variability):
    from competitive_wtc_recurrence30_agreement import components
    a,b=np.asarray(pilots, dtype=float)
    mean=(a+b)/2
    cross, power = a*b, mean**2
    global_gain = reliability_weights(cross.sum(axis=1),power.sum(axis=1))
    empirical = np.zeros_like(mean)
    pooled = np.zeros_like(mean)
    partitions = np.array_split(np.argsort(variability, kind='stable'), min(8,len(variability)))
    for part in partitions:
        c,p = cross[:,part].sum(axis=1), power[:,part].sum(axis=1)
        # First average across coordinates, then shrink toward the other targets.
        c_prior = (c.sum()-c)/max(1,len(c)-1)
        p_prior = (p.sum()-p)/max(1,len(c)-1)
        empirical[:,part] = mean[:,part]*reliability_weights(c+c_prior,p+p_prior)[:,None]
        pooled[:,part] = mean[:,part]*reliability_weights(c_prior,p_prior)[:,None]
    common, specific, _ = components(np.stack([a,b]))
    centered=a.mean(0),b.mean(0)
    cm=(centered[0]+centered[1])/2
    common_gain=reliability_weights(np.array([centered[0]@centered[1]]), np.array([cm@cm]))[0]
    # Select rank by reconstructing the other pilot; held wells never enter this choice.
    ranks=sorted({0,1,2,4,8,min(mean.shape)} & set(range(min(mean.shape)+1)))
    def reconstructed(x):
        u,s,v=np.linalg.svd(x, full_matrices=False)
        return [(u[:,:r]*s[:r])@v[:r] for r in ranks]
    for_a,for_b = reconstructed(a),reconstructed(b)
    losses=[np.mean(np.abs(f-b))+np.mean(np.abs(g-a)) for f,g in zip(for_a,for_b)]
    best=int(np.argmin(losses))
    return dict(pilot_target_bin=empirical,pilot_pool_bin=pooled,pilot_target_global=mean*global_gain[:,None],
                pilot_raw=mean,pilot_hon_constant=mean/16,pilot_hon_agreement=.5*(common+specific),
                pilot_common=np.broadcast_to(common_gain*cm,mean.shape),pilot_svd=reconstructed(mean)[best])


def freeze(panel_file, raw, edges_file, queries, protected, output):
    with np.load(panel_file,allow_pickle=False) as p:
        genes=p['genes'].astype(str).tolist()
        keep=[i for i,t in enumerate(p['targets'].astype(str)) if t not in protected]
        train=p['targets'][keep].astype(str).tolist()
        y=p['npc'][:,keep,:].mean(axis=0,dtype=float)
    all_targets=sorted(set(train)|set(queries))
    donor=nour(raw,all_targets,genes).astype(float)
    edges=signed_edges(edge_records(edges_file),all_targets,genes)
    ti=[all_targets.index(t) for t in train]; qi=[all_targets.index(t) for t in queries]
    methods,w,s=fit_and_predict(donor[ti],y,edges[ti],donor[qi],edges[qi])
    np.savez_compressed(output, methods=np.array(list(methods)), targets=np.array(queries), genes=np.array(genes),
                        predictions=np.stack(list(methods.values())), variability=np.median(np.abs(y),axis=0))
    return dict(sha256=digest(output), panel_sha256=digest(panel_file), network_sha256=digest(edges_file),
                executable_sha256=digest(Path(__file__)), training_targets=train, forecast_targets=queries,
                weights=w.tolist(), marginal_gains=s.tolist(), regulatory_edges=dict(zip(queries,(edges[qi]!=0).sum(axis=1).tolist())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("panel","raw","edge_tsv","roster","output"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    spec=json.loads(args.roster.read_text())
    seal=freeze(args.panel,args.raw,args.edge_tsv,spec["queries"],spec["protected"],args.output)
    seal["roster_sha256"]=digest(args.roster)
    args.output.with_suffix(".json").write_text(json.dumps(seal,indent=2)+"\n")
