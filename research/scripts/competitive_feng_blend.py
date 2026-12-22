"""Evaluate a fixed KOLF-to-Feng ensemble on previously excluded intervention identities."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import norm

from competitive_crispri import dump,load
from competitive_expanded import partition
from competitive_expanded_inputs import save
from competitive_expanded_liu import forecast
from competitive_median import file_hash
from competitive_pluripotent_inputs import feng,nour
from predict_expanded_stem import apply


SALT="feng-blend-independent-500-v1/"
METHODS=("blend","shrunk_slope","liu_bilinear","scaled_donor")


def roster(targets,genes,used,count):
    eligible=set(targets).intersection(genes)-set(used)
    return sorted(eligible,key=lambda name:sha256((SALT+name).encode()).digest())[:count]


def register(atlas,expanded,previous,work,results):
    work.mkdir(parents=True,exist_ok=True)
    registry=load(results/"competitive_expanded_split.json");genes=registry["genes"];old=registry["targets"]
    groups={"expanded":set(old),"h1":set(load(results/"competitive_crispri_genome_frozen.json.gz")["targets"]),
            "identity":set(sum(load(results/"competitive_identity_frozen.json.gz")["cohorts"],[])),
            "fresh_quantile":set(load(results/"competitive_fresh_quantile_frozen.json.gz")["held"]),
            "open2026":set(load(results/"competitive_open2026_frozen.json.gz")["targets"])}
    for key in ("competitive_pathway_frozen","competitive_pathway_kolf_frozen"):
        prior=load(results/(key+".json.gz"))
        groups[key]=set(prior["development"]+prior["validation"]+prior["targets"])
    used=set.union(*groups.values());available=load(atlas/"nour_meta.json")["perts"]
    held=roster(available,genes,used,500)
    if len(held)<3:raise ValueError("Fewer than three new eligible candidates")
    dev=registry["splits"]["development"];validation=registry["splits"]["validation"]
    split=work/"split.json.gz"
    dump(split,dict(genes=genes,splits=dict(development=dev,validation=validation,test=held)))
    old_names,old_x=partition(expanded/"source.npz",registry,old)
    _,truth=partition(expanded/"development.npz",registry,dev)
    _,valid=partition(expanded/"validation.npz",registry,validation)
    if file_hash(previous)!=load(results/"competitive_fresh_quantile_frozen.json.gz")["sha256"]:
        raise ValueError("The previous 4,494-gene axis has changed")
    with np.load(previous) as before:
        previous_genes=before["genes"].tolist()
        if len(previous_genes)!=4494:raise ValueError("Wrong original downstream panel")
    readouts=np.isin(genes,previous_genes)&~np.isin(genes,held)&np.isfinite(truth).all(0)&np.isfinite(valid).all(0)
    axes=np.array(genes)[readouts];np.savez_compressed(work/"panel.npz",genes=axes)
    x=nour(atlas,held,genes)
    if not np.isfinite(x).all():raise ValueError("New KOLF donor contains absent measurements")
    lookup={g:i for i,g in enumerate(old_names)}
    save(work/"source.npz",dev+validation+held,genes,np.vstack([old_x[[lookup[g] for g in dev+validation]],x]).astype(np.float32))
    for name in ("development.npz","validation.npz"):
        destination=work/name
        if not destination.exists():destination.symlink_to((expanded/name).resolve())
    with np.load(expanded/"expanded_fit.npz") as model:
        if model["genes"].tolist()!=genes:raise ValueError("Wrong portable shrunk-slope model gene axis")
        slope=apply(model,x)[:,readouts].astype(np.float32)
    np.savez_compressed(work/"slope.npz",targets=np.asarray(held),genes=axes,shrunk_slope=slope,center=truth[:,readouts].mean(0))
    dump(results/"competitive_feng_blend_roster.json.gz",dict(salt=SALT,held=held,
         previously_examined=len(used),excluded_sizes={k:len(v) for k,v in groups.items()},available=len(set(available).intersection(genes)-used),
         genes=axes.tolist(),former_panel_sha256=file_hash(previous),project_fit_sha256=file_hash(expanded/"expanded_fit.npz"),
         donor_sha256=file_hash(work/"source.npz"),split_sha256=file_hash(split)))
    print("Registered",len(held),"targets",len(axes),"readouts",flush=True)


def freeze(work,upstream,results):
    checked=load(results/"competitive_feng_blend_roster.json.gz")
    if file_hash(work/"split.json.gz")!=checked["split_sha256"] or file_hash(work/"source.npz")!=checked["donor_sha256"]:
        raise ValueError("Registered KOLF intervention or source changed")
    reference=work/"liu.npz";ledger=results/"competitive_feng_blend_liu.json.gz"
    forecast(work,work/"split.json.gz",upstream,reference,ledger,work/"panel.npz")
    with np.load(reference) as ref,np.load(work/"slope.npz") as slope:
        target=slope["targets"].tolist();genes=slope["genes"].tolist()
        if target!=checked["held"] or genes!=checked["genes"] or target!=ref["targets"].tolist():
            raise ValueError("Parent and registered forecast axes differ")
        lookup={g:i for i,g in enumerate(ref["genes"].tolist())};cols=[lookup[g] for g in genes]
        old=slope["shrunk_slope"];liu=ref["tuned_bilinear"][:,cols];direct=ref["donor_scaled"][:,cols]
        arrays=dict(shrunk_slope=old,liu_bilinear=liu,scaled_donor=direct,blend=(.5*old+.5*liu).astype(np.float32))
        if any(not np.isfinite(x).all() for x in arrays.values()):raise ValueError("Nonfinite held forecast")
        np.savez_compressed(work/"bank.npz",targets=np.asarray(target),genes=np.asarray(genes),center=slope["center"],**arrays)
    dump(results/"competitive_feng_blend_frozen.json.gz",dict(bank_sha256=file_hash(work/"bank.npz"),
         arrays={k:sha256(a.tobytes()).hexdigest() for k,a in arrays.items()},reference_sha256=file_hash(reference),
         registration_sha256=file_hash(results/"competitive_feng_blend_roster.json.gz"),selection_sha256=file_hash(ledger),
         blend_weights=[.5,.5],settings=load(ledger)["best"]["tuned_bilinear"]))
    print("Seal",file_hash(work/"bank.npz"),flush=True)


def identity_statistic(truth,predicted):
    def units(x):
        centered=x.astype(float)-x.mean(axis=1,dtype=float,keepdims=True)
        scale=np.linalg.norm(centered,axis=1,keepdims=True)
        return np.divide(centered,scale,out=np.zeros_like(centered),where=scale>1e-12)
    n=len(truth)
    if n<3 or truth.shape!=predicted.shape:raise ValueError("Three matched interventions are required")
    correlation=units(truth)@units(predicted).T
    diagonal=np.diag(correlation);matches=diagonal.sum();mismatches=correlation.sum()-matches
    loo_mismatch=mismatches-correlation.sum(0)-correlation.sum(1)+2*diagonal
    loo=(matches-diagonal)/(n-1)-loo_mismatch/((n-1)*(n-2))
    return float(matches/n-mismatches/(n*(n-1))),loo


def score(atlas,work,results):
    sealed=load(results/"competitive_feng_blend_frozen.json.gz");path=work/"bank.npz"
    if file_hash(path)!=sealed["bank_sha256"]:raise ValueError("Frozen ensemble changed before outcomes")
    with np.load(path) as bank:
        names=bank["targets"].tolist();genes=bank["genes"].tolist()
        forecast_arrays={m:bank[m] for m in METHODS};center=bank["center"]
    # The receiving atlas is opened for the first time here, after every forecast is sealed.
    observed=feng(atlas,"GenomeWideScreen",names,genes)
    save(work/"observed.npz",names,genes,observed)
    rows=np.isfinite(observed).sum(1)>=100
    keep=np.isfinite(observed[rows]).all(0)
    truth=observed[rows][:,keep].astype(float);center=center[keep]
    if len(truth)<3 or keep.sum()<100:raise ValueError("Insufficient complete outcomes")
    error={};stat={};leave={};summary={}
    for key in METHODS:
        pred=forecast_arrays[key][rows][:,keep].astype(float)
        error[key]=abs(pred-truth).mean(1)
        stat[key],leave[key]=identity_statistic(truth-center,pred-center)
        summary[key]=dict(mae=float(error[key].mean()),specificity=stat[key])
    n=len(truth);rng=np.random.default_rng(55019);draws=rng.integers(n,size=(20000,n))
    comparisons={}
    for m in METHODS[1:]:
        difference=error[m]-error["blend"];boot=difference[draws].mean(1)
        advantage=stat["blend"]-stat[m];loo=leave["blend"]-leave[m]
        se=np.sqrt((n-1)/n*np.sum((loo-loo.mean())**2))
        comparisons[m]=dict(mae_gain=float(difference.mean()),mae_95=np.quantile(boot,[.025,.975]).tolist(),
            association_gain=float(advantage),association_95=(advantage+np.array([-1,1])*norm.ppf(.975)*se).tolist(),
            mae_simultaneous_lower=float(np.quantile(boot,.0125)),association_simultaneous_lower=float(advantage-norm.ppf(.9875)*se))
    gates={m:all(comparisons[m][k]>0 for k in ("mae_simultaneous_lower","association_simultaneous_lower"))
           for m in ("shrunk_slope","liu_bilinear")}
    dump(results/"competitive_feng_blend_scores.json.gz",dict(reserved=len(names),received=n,readouts=int(keep.sum()),
         dropped_genes=np.array(genes)[~keep].tolist(),missing=np.array(names)[~rows].tolist(),targets=np.array(names)[rows].tolist(),
         summary=summary,paired=comparisons,superiority_by_parent=gates,superior_on_both=all(gates.values()),
         bank_sha256=sealed["bank_sha256"],observation_sha256=file_hash(work/"observed.npz")))
    print(summary,comparisons,gates,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);sub=cli.add_subparsers(dest="stage",required=True)
    for name,fields in (("register",("atlas","expanded","previous","work","results")),("freeze",("work","upstream","results")),
                        ("score",("atlas","work","results"))):
        p=sub.add_parser(name)
        for field in fields:p.add_argument(field,type=Path)
    a=vars(cli.parse_args());{"register":register,"freeze":freeze,"score":score}[a.pop("stage")](**a)
