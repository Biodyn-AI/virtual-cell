"""Compose a sealed signed25 mean with fixed empirical H1 control-cell variation."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from competitive_arc_reference import digest
from competitive_crispri import dump, load
from competitive_luan import index
from competitive_luan_de import OriginalCounts
from competitive_population_render import render_target, sample_cells


JOINT = "fc849bbf88fc103360e7ece5013daac11b192da060a4ce2b982d1b8e1e82dd5e"
JOINT_SELECTION = "d2134806c2a3b2532a27d7afaa092788c58643bbe0092497255c723540489d6d"
JOINT_SEAL = "63fee408aceab9cef3ecdb7a5d240c126d2ab3df281f2c514c3c7d3605c5ca6d"


def freeze(joint, joint_seal, joint_selection, cascade, capsule, output, seal):
    selected = load(joint_selection); cells = load(cascade); registered = load(joint_seal)
    if (digest(joint), digest(joint_selection), digest(joint_seal)) != (JOINT, JOINT_SELECTION, JOINT_SEAL):
        raise ValueError("The original expression model or its registered selection changed")
    if selected["physical"] != "signed25" or cells["variable"] != "centered_empirical":
        raise ValueError("Empirical-cell and signed25 composition requires both earlier selections")
    if digest(capsule) != cells["sha256"]:
        raise ValueError("Original population model changed")
    with np.load(joint) as hybrid, np.load(capsule) as original:
        genes = hybrid["genes"].tolist(); control = hybrid["control"]
        if genes != original["genes"].tolist() or not np.array_equal(control, original["control"]):
            raise ValueError("Population models use different reference H1 controls")
        bank = dict(genes=np.array(genes), control=control)
        for split in ("validation","test"):
            key=split+"_mean_signed25"; mean=hybrid[key]; targets=hybrid[split+"_targets"].tolist()
            if sha256(mean.tobytes()).hexdigest()!=registered["arrays"][key]:
                raise ValueError("The frozen signed25 profile changed")
            rows=index(original[split+"_targets"],targets)
            bank.update({split+"_signed25":mean,split+"_counts":original[split+"_counts"][rows],
                         split+"_targets":np.array(targets)})
    np.savez_compressed(output,**bank)
    dump(seal,dict(sha256=digest(output),fixed_methods=["signed25_empirical","signed25_tiled"],
                   joint_sha256=JOINT,joint_selection_sha256=JOINT_SELECTION,joint_seal_sha256=JOINT_SEAL,
                   population_selection_sha256=digest(cascade)))


def materialize(controls, genes, target, split, n, means, requested=None):
    names = genes if requested is None else requested
    cols = index(genes,names)
    chosen = sample_cells([target],[n],len(controls.labels),split)[0]
    values = np.empty((n,len(cols)),dtype=np.float32)
    fallback = 0
    # Consecutive blocks avoid a second read of the original matrix for nearby requested genes.
    for start in sorted({(j//64)*64 for j in cols}):
        end=min(start+64,len(genes))
        output_cols=[i for i,j in enumerate(cols) if start<=j<end]
        gene_cols=np.array([cols[i] for i in output_cols])
        ref=controls.normalized(start,end,53912.)
        source=ref[np.ix_(gene_cols-start,chosen)]
        rendered,missing=render_target(source,means[gene_cols],"empirical")
        values[:,output_cols]=rendered.T
        fallback+=missing
    return dict(target=np.array(target),split=np.array(split),genes=np.array(names),cells=values,
                sampled_training_control_indices=chosen,requested_means=means[cols],fallbacks=np.array(fallback))


def compare(new, previous, published_joint, source, out):
    from competitive_luan_des import official_functions
    from competitive_population_score import paired
    measured=load(new); earlier=load(previous); original=load(published_joint)
    if measured["targets"]!=earlier["targets"] or measured["targets"]!=original["targets"]:
        raise ValueError("Perturbations differ across composition references")
    current=measured["per_target"]["signed25_empirical"]; previous_cells=earlier["per_target"]["centered_empirical"]
    lut=original["models"]["signed25"]["per_target"]
    earlier_tile={name:lut[name] for name in ("des","pds","mae")}
    matched=measured["per_target"]["signed25_tiled"]
    max_error={k:float(np.max(abs(np.array(matched[k])-earlier_tile[k]))) for k in earlier_tile}
    curves={"centered_empirical":previous_cells,"signed25_tiled":matched}
    rng=np.random.default_rng(31937).integers(len(measured["targets"]),size=(5000,len(measured["targets"])))
    comparisons={}
    with official_functions(source) as (_,_,operators):
        for name,reference in curves.items():
            diff=paired(current,reference,rng,operators)
            for k in ("pds","mae"):
                d=np.array(current[k])-reference[k]
                diff[k]=float(d.mean());diff[k+"_interval"]=np.quantile(d[rng].mean(axis=1),[.025,.975]).tolist()
            changes=np.array(current["des"])-reference["des"]
            diff.update(des_wins=int((changes>0).sum()),des_ties=int((changes==0).sum()),des_losses=int((changes<0).sum()))
            comparisons[name]=diff
    dump(out,dict(paired=comparisons,original_tiled_max_abs_difference=max_error))


def named(archive,target,out,requested):
    with np.load(archive/"derived"/"joint-means.npz") as m:
        genes=m["genes"].tolist()
        split=next((s for s in ("validation","test") if target in m[s+"_targets"]),None)
        if split is None: raise ValueError(f"Target {target} is absent from the archived signed25 panels")
        row=m[split+"_targets"].tolist().index(target)
        controls=OriginalCounts(archive/"train-ranges","train",[],genes)
        result=materialize(controls,genes,target,split,int(m[split+"_counts"][row]),
                           m[split+"_signed25"][row],requested)
    np.savez_compressed(out,**result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    command=cli.add_subparsers(dest="stage",required=True)
    p=command.add_parser("freeze")
    for k in ("joint","joint_seal","joint_selection","cascade","capsule","output","seal"):p.add_argument(k,type=Path)
    p=command.add_parser("compare")
    for k in ("new","previous","published_joint","source","out"):p.add_argument(k,type=Path)
    p=command.add_parser("named")
    p.add_argument("archive",type=Path);p.add_argument("target");p.add_argument("out",type=Path)
    p.add_argument("--gene",action="append",dest="requested")
    options=vars(cli.parse_args())
    {"freeze":freeze,"named":named,"compare":compare}[options.pop("stage")](**options)
