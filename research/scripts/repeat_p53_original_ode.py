"""Reproduce the published Konrath model using its native parameter set and two independent solvers."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.io import loadmat
from repeat_turnover_sparse_source import save_json, save_npz


def derivatives(_time, state, p, f, damage):
    # The variable names follow modelKonrath2020_p53.m in the public BioModels archive.
    p53, active, mdm_rna, mdm, wip_rna, wip, atm = state
    (_, Ts, Tw, am, ampa, ampi, api, a_s, asm, aw, awpa, aws, bpamt, amt,
     bmt, bmtm, bp, bs, bsp, bpawt, awt, bwt, bwtw, ns, nw) = p
    bmt_fc, bmtm_fc, bp_fc, bs_fc, bwt_fc, bwtw_fc = f
    activated=bsp*p53*atm**ns/(atm**ns+Ts**ns)
    reverted=awpa*wip*active
    return np.asarray([
        bp*bp_fc+reverted-api*p53-ampi*mdm*p53-activated,
        activated-ampa*mdm*active-reverted,
        bmt*bmt_fc+bpamt*active-amt*mdm_rna,
        bmtm*bmtm_fc*mdm_rna-asm*mdm*atm-am*mdm,
        bwt*bwt_fc+bpawt*active-awt*wip_rna,
        bwtw*bwtw_fc*wip_rna-aw*wip,
        bs*bs_fc*damage-aws*atm*wip**nw/(wip**nw+Tw**nw)-a_s*atm,
    ])


def verify(root):
    import roadrunner
    path=root/"published_model"
    manifest=json.loads((root/"biomodel_files.json").read_text())
    for item in [i for group in manifest.values() for i in group]:
        f=path/item["name"]
        if hashlib.sha256(f.read_bytes()).hexdigest()!=item["sha256sum"]:raise ValueError("Published model member changed")
    native=loadmat(path/"parameters.mat",simplify_cells=True)
    time=np.arange(1441)/60.
    reference=[];independent=[];initial=[]
    for i,letter in enumerate("abcdefghij"):
        sbml=next(path.glob(f"*_subpopulation_{letter}_l2v4.xml"))
        rr=roadrunner.RoadRunner(str(sbml))
        rr.integrator.relative_tolerance=1e-9;rr.integrator.absolute_tolerance=1e-11
        sampled=rr.simulate(0,24,1441,["time","p53_obs"])
        p=native["p"];factor=native["fc"][i::10]
        # The MATLAB author runner starts at seven zeros and equilibrates for 50 h with damage off.
        initial_result=solve_ivp(derivatives,(0,50),np.zeros(7),args=(p,factor,0.),method="LSODA",rtol=1e-9,atol=1e-11)
        if not initial_result.success:raise ValueError(initial_result.message)
        x0=initial_result.y[:,-1];initial.append(x0)
        values=solve_ivp(derivatives,(0,24),x0,args=(p,factor,1.),method="LSODA",t_eval=time,rtol=1e-9,atol=1e-11)
        if not values.success:raise ValueError(values.message)
        obs=np.log10(native["os"]+native["sc"]*(values.y[0]+values.y[1]))
        reference.append(obs);independent.append(np.asarray(sampled)[:,1].copy())
    reference=np.stack(reference);independent=np.stack(independent)
    delta=abs(reference-independent)
    if not np.isfinite(delta).all():raise ValueError("Nonfinite public-model trajectories")
    output=root/"published_ode_trajectories.npz"
    save_npz(output,dict(hours=time,matlab_equations=reference,sbml=independent,initial=np.asarray(initial),
             source_weights=np.array([41,36,27,18,30,42,18,30,13,26]),subpopulation=np.array(list("abcdefghij"))))
    save_json(output.with_suffix(".json"),dict(revision="MODEL2004300002",original_files=len([i for g in manifest.values() for i in g]),
            output=hashlib.sha256(output.read_bytes()).hexdigest(),implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            package_version=roadrunner.__version__,per_population_max_delta=delta.max(axis=1).tolist(),
            max_delta=float(delta.max()),passed=bool(delta.max()<1e-3)))
    if delta.max()>=1e-3:raise ValueError("Published MATLAB and SBML implementations require reconciliation")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("archive",type=Path);args=cli.parse_args();verify(args.archive)
