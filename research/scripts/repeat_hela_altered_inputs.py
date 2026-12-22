"""Form a blinded HeLa forecast packet from native counts and published gene-level priors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from repeat_dry_mass_score import immutable
from repeat_erk_pulse_source import digest
from repeat_hela_conversion_evaluation import aggregate_counts
from repeat_hela_parent_transfer import parent_transfer
from repeat_rna_base_washout import predict_decay, project_counts


def read(path):
    with np.load(path) as bank:
        return dict(bank)


def describe_baseline(counts, calibration, positions):
    """Match the prior assay's baseline normalization on selected calibration genes."""
    reads, covered, converted, _ = counts.sum(axis=1).T
    typical = converted[calibration].sum() / covered[calibration].sum()
    initial = project_counts(converted, covered, typical)
    replicate = np.divide(counts[:,:,2], counts[:,:,1], out=np.full(counts.shape[:2], np.nan),
                          where=counts[:,:,1]>0)
    # A missing entire baseline is permitted outside the enrolled gene subset.
    present = (counts[:,:,1]>0).any(1)
    spread = np.zeros(len(covered))
    spread[present] = np.nanmax(replicate[present],axis=1)-np.nanmin(replicate[present],axis=1)
    pooled = np.divide(converted,covered,out=np.full(len(covered),typical),where=covered>0)
    x = np.column_stack((pooled,initial,np.log1p(covered),np.log1p(converted),np.log1p(reads),
                         np.log1p(positions),np.log1p(covered/np.maximum(reads,1)),spread,
                         (counts[:,:,1]>0).sum(axis=1)))
    return x, initial


def robust_scale(column, available, calibration):
    center = np.median(column[available & calibration])
    low, high = np.quantile(column[available & calibration], [.25, .75])
    if not high > low:
        raise ValueError("Degenerate published rate on the parental calibration population")
    return np.where(available,(column-center)/(high-low),0.)


def construct(root):
    family = root.parent/"2026-12-07-repeat-hela-rna-conversion"
    bric = family/"historical_compendium"
    saluki = bric/"saluki"
    anchor_design = json.loads((saluki/"design.json").read_text())
    prior_design = json.loads((bric/"design.json").read_text())
    original_packet = read(saluki/"public_packet.npz")
    external = read(family/"inputs/external_features.npz")
    roster = read(family/"inputs/roster.npz")
    genes = roster["genes"]
    selected = read(root/"roster.npz")["eligible"]
    assert np.array_equal(external["genes"], genes) and selected.sum()==1758
    split = roster["train"]
    folds = np.array([int.from_bytes(hashlib.sha256(("altered-hela-oof-v1/"+g).encode()).digest()[:8],"big")%4 for g in genes])
    positions = pd.Index(genes)
    deposited = read(saluki/"published_gene_predictions.npz")
    seq = pd.Series(-deposited["mean"],index=deposited["genes"]).reindex(genes).to_numpy()
    seq_sd = pd.Series(deposited["std"],index=deposited["genes"]).reindex(genes).fillna(0.).to_numpy()
    cols = ["Akimitsu_BrU_HeLa_1","Oberdoerffer_BrU_HeLa_1"]
    table = pd.read_csv(bric/"all_HLs_human.txt.gz",sep="\t",usecols=["ensembl_gene_id",*cols]).set_index("ensembl_gene_id")
    hours = 10**table.reindex(genes)[cols].to_numpy()-.1
    measured = np.isfinite(hours)
    n_prior = measured.sum(1)
    fields = {}
    parameters = {}
    for site, key in (("Basel","basel_counts"),("Wang","other_counts")):
        wild_counts = np.zeros_like(roster[key])
        for sub,mask in (("inputs",split),("held",~split)):
            bank = read(family/sub/(site+("_calibration.npz" if sub=="inputs" else "_receiving.npz")))
            assert np.array_equal(bank["genes"],genes[mask])
            wild_counts[mask]=bank["counts"]
        wild_y = aggregate_counts(wild_counts)
        wild_depth = wild_counts[:,:,1].sum(axis=1)
        alt0 = read(root/(site+"_baseline.npz"))
        alt_cal = read(root/(site+"_calibration.npz"))
        assert np.array_equal(alt0["genes"],genes) and np.array_equal(alt_cal["genes"],genes[selected&split])
        y = np.full(len(genes),np.nan)
        y[selected&split]=aggregate_counts(alt_cal["counts"])
        local_train=split & np.isfinite(wild_y)
        wild_x,wild_initial=describe_baseline(roster[key],split,roster["positions"])
        alt_x,alt_initial=describe_baseline(alt0["counts"],split&selected,roster["positions"])
        published_rate = np.log(np.log(2)/hours) - prior_design["sites"][site]["center_log_rates"]
        bric_rate = np.nansum(published_rate,axis=1)/np.maximum(n_prior,1)
        seq_rate = robust_scale(seq,np.isfinite(seq),local_train)
        measured_rate = robust_scale(bric_rate,n_prior>0,local_train)
        rate = (seq_rate+measured_rate)/np.maximum(np.isfinite(seq).astype(int)+(n_prior>0),1)
        parameters[site]=anchor_design["parameters"][site+"/combined"]
        bg = parameters[site][2]
        wild = predict_decay(wild_initial,rate,6.,*parameters[site])
        altered = predict_decay(alt_initial,rate,6.,*parameters[site])
        # Ensure exact transfer of the earlier rate estimate, including missing-gene fallbacks.
        for role in ("train","query"):
            mask=original_packet[role+"_sites"]==site
            idx=positions.get_indexer(original_packet[role+"_genes"][mask])
            np.testing.assert_allclose(wild[idx],original_packet[role+"_X"][mask,65],rtol=0,atol=2e-14)
        flat_params=json.loads((family/"packet.json").read_text())["training"][site]["constant_rate"]
        wf=predict_decay(wild_initial,np.zeros(len(genes)),6.,*flat_params)
        af=predict_decay(alt_initial,np.zeros(len(genes)),6.,*flat_params)
        legacy=json.loads((family/"packet.json").read_text())["training"][site]["calibrated_rate"]
        previous=predict_decay(alt_initial,external["rate"],6.,*legacy)
        obs=np.where(np.isfinite(wild_y),wild_y,wild)
        def transfer(prior=200.,amplitude=True):
            return parent_transfer(altered,wild,wild_y,wild_depth,alt_initial,wild_initial,bg,prior,amplitude)
        controls={"kinetic":altered, "unchanged_parent":obs, "initial":alt_initial, "gene_independent":af,
                  "no_amplitude":transfer(amplitude=False), "legacy_kinetic":previous,
                  "constant_rate_transfer":parent_transfer(af,wf,wild_y,wild_depth,alt_initial,wild_initial,flat_params[2]),
                  "initial_shift_transfer":np.clip(obs+alt_initial-wild_initial,0,1)}
        for prior in (0,20,200,2000):
            controls["parent_transfer_"+str(prior)]=transfer(prior)
        # Keep the older feature layout identical for the dedicated wild-type-trained tree control.
        def legacy_features(local,kinetic,flat):
            return np.column_stack((np.full(len(genes),site=="Wang"),local,external["X"],kinetic,flat))
        earlier=legacy_features(alt_x,previous,af)
        wild_earlier=legacy_features(wild_x,predict_decay(wild_initial,external["rate"],6.,*legacy),wf)
        features=np.column_stack((earlier,wild_x,obs,wild,np.isfinite(wild_y),np.log1p(wild_depth),
                                  np.nan_to_num(published_rate),measured,bric_rate,seq_rate,seq_sd,np.isfinite(seq),
                                  rate,*controls.values()))
        assert np.isfinite(features).all() and earlier.shape[1]==51
        for role,mask in (("train",selected & split & np.isfinite(y)),("query",selected & ~split)):
            data={"ids":np.array([site+"/"+g for g in genes[mask]]),"sites":np.full(mask.sum(),site),
                  "genes":genes[mask],"X":features[mask],"earlier":earlier[mask],"fold":folds[mask],
                  "anchor":controls["parent_transfer_200"][mask],"wt":wild_y[mask],
                  "prior_coverage":np.column_stack((n_prior[mask],np.isfinite(seq[mask]))),
                  "physics":np.column_stack(list(controls.values()))[mask]}
            if role=="train":data["y"]=y[mask]
            for k,arr in data.items():fields.setdefault(role+"_"+k,[]).append(arr)
        # Historical predictor uses the original WT calibration population, with no altered six-hour labels.
        for k,arr in {"X":wild_earlier[local_train],"y":wild_y[local_train],"sites":np.full(local_train.sum(),site)}.items():
            fields.setdefault("historical_"+k,[]).append(arr)
    output=root/"inputs.npz"
    np.savez_compressed(output,**{k:np.concatenate(v) for k,v in fields.items()},physical_names=list(controls))
    immutable(root/"packet.json",dict(sha256=digest(output),code=digest(Path(__file__)),protocol=digest(root/"registered_plan.md"),
              baseline=digest(root/"baseline.json"),calibration=digest(root/"calibration.json"),wild_type_design=anchor_design["source"],
              parameters=parameters,receiving_outcomes=0,columns=features.shape[1],
              training=[len(x) for x in fields["train_y"]],receiving=[len(x) for x in fields["query_ids"]]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    construct(parser.parse_args().root)
