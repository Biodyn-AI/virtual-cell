"""Issue study 637. No response measurements, assay masks, fitting or scoring."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from scripts.systems_cell_issue import REPO, digest
from scripts.systems_proteostasis_issue import (
    ATLAS, ISSUE, FILES as PREVIOUS, admitted, assemble, inputs, inventory, movement,
)
from vhcell.systems_cell import CLOCKS
from vhcell.systems_promoters import MODES, configure, shuffle_indices, simulate

PLAN = "2d3e89b0ab7fbfbcff315f1e35fa64941b48b4527b140309f45d7096f8164b7c"
LEGACY = "bf0d68f9a8dfba3aa2e05078a50775330265b36947b445f0e1474b0e999667f3"
CHROMATIN = "77d53287034e18c69fcf8d0b0659283f0d71cc6e9d72c0634ecf5ac85878fc97"
STABILITY = "6697dfcbed94151f7d601daaebbb566129aabdbda92ab8c16393999033c42574"
FILES = ("docs/systems_promoters_plan.md", "src/vhcell/systems_promoters.py",
         "scripts/systems_promoters_issue.py", "tests/test_systems_promoters.py",
         "tests/test_systems_promoters_issue.py", *PREVIOUS)
DIAGNOSTICS = ("zero", "tiny", "half_step")


def guard(allowed):
    """Allow only listed USB inputs and outputs, and reject assay paths anywhere."""
    approved = {os.path.realpath(p) for p in allowed}
    def inspect(event, args):
        admitted(event, args)
        if event == "open" and isinstance(args[0], (bytes, str)):
            name = os.path.abspath(os.fsdecode(args[0]))
            if name.startswith("/Volumes/EXTERNAL_USB/") and os.path.realpath(name) not in approved:
                raise PermissionError("Unexpected external path: "+name)
    return inspect


def validate(meta, chrom, stability):
    for bank in (chrom, stability):
        if not np.array_equal(bank["genes"], meta["genes"]):
            raise ValueError("Mismatched coding catalog")
    if not np.array_equal(np.sort(stability["rna_half_min"]),
                          np.sort(stability["rna_shuffle_min"]), equal_nan=True):
        raise ValueError("Altered half-time distribution")
    if not np.array_equal(np.isnan(stability["rna_half_min"]),
                          np.isnan(stability["rna_shuffle_min"])):
        raise ValueError("Altered missingness")


def load(root, pin, name, keys):
    path = inventory(root/"issued", pin, [name])[name]
    with np.load(path) as bank:
        return {key: bank[key] for key in keys}


def resources():
    """Only pause at mode boundaries. Do not change solver settings under pressure."""
    if sys.platform == "darwin":
        while subprocess.check_output(
                ["sysctl","-n","kern.memorystatus_vm_pressure_level"]).strip() != b"1":
            print("Waiting for normal memory pressure", flush=True)
            time.sleep(12)


def trusted_paths(cell, atlas, legacy, chromatin, stability, dest):
    sources = {
        cell: ["drivers.json"],
        atlas: [k+".npz" for k in ("metadata","signaling","transcription","pathways",
                                    "pathways_shuffle","gpr","gpr_shuffle")],
        legacy: ["full.npz"], chromatin: ["priors.npz"], stability: ["stability.npz"]}
    paths = [root/"issued"/key for root, keys in sources.items() for key in [*keys, "issued.json"]]
    return [*paths, *(dest/(name+".npz") for name in (*MODES,*DIAGNOSTICS)),
            dest/"issued.json", *(REPO/key for key in FILES)]


def mechanism_summary(meta, chrom, stability, net, switch):
    idx, strata = shuffle_indices(meta,chrom,stability)
    observed = np.isfinite(stability["native_min"])
    borrowed = np.isfinite(stability["rna_half_min"]) & ~observed
    levels = dict(native=observed, external=borrowed, default=~observed & ~borrowed,
                  mapped=chrom["available"][:,0], paired=chrom["available"][:,:2].all(1),
                  positive_basal=meta["basal"][:,0] > 0)
    strata_counts = {k:{label:int((group & v).sum()) for label,v in levels.items()}
                     for k,group in {"all":np.ones(len(observed),bool), "direct":net.direct,
                                     "peer":net.support>0,"other":~net.direct & (net.support==0)}.items()}
    summaries = {key:np.percentile(series,[0,25,50,75,100]).tolist()
                 for key,series in {"active":switch.f,"responsive":switch.g,
                                    "switch_minutes":switch.tau}.items()}
    return dict(coverage=strata_counts, quartiles=summaries, shuffle_strata=strata,
                reassigned=int((idx != np.arange(len(idx))).sum()),
                altered=int(((switch.g[idx]!=switch.g)|(switch.tau[idx]!=switch.tau)).sum()))


def issue(cell, atlas, legacy, chromatin, stability, dest):
    code = {k:digest(REPO/k) for k in FILES}
    prior = inventory(legacy/"issued", LEGACY, ["full.npz"])["full.npz"]
    previous = json.loads((legacy/"issued/issued.json").read_bytes())["code"]
    if code[FILES[0]] != PLAN or not all(code[k] == previous[k] for k in PREVIOUS):
        raise ValueError("Different plan or original simulation")
    driver,meta,layers = inputs(cell,atlas)
    chrom = load(chromatin, CHROMATIN, "priors.npz", (
        "genes","channels","available","overlap_bp","upstream_bp","promoter_shared"))
    clocks = load(stability, STABILITY, "stability.npz", (
        "genes","native_min","rna_half_min","rna_shuffle_min"))
    validate(meta,chrom,clocks)
    summary = dict(study=637, code=code, cell=ISSUE, atlas=ATLAS, legacy=LEGACY,
                   chromatin=CHROMATIN, stability=STABILITY, minutes=CLOCKS, nominee="full",
                   forecasts=list(MODES), diagnostics=list(DIAGNOSTICS), modes={}, files={})
    dest.mkdir()
    resources()
    reference_net = assemble(meta,layers,"full")
    old = simulate(reference_net,CLOCKS,driver,None)
    with np.load(prior) as original:
        for k,v in dict(genes=reference_net.genes,nodes=reference_net.nodes,
                        minutes=CLOCKS,**old).items():
            np.testing.assert_array_equal(original[k],v)
    summary["exact_replay"] = digest(prior)
    print("Reproduced 625 including every prior state", flush=True)

    for name in ("full", *DIAGNOSTICS, *MODES[1:]):
        resources()
        start = time.monotonic()
        mode = "full" if name in DIAGNOSTICS else name
        adjusted,kind,switch,_ = configure(meta,chrom,clocks,mode)
        net = assemble(adjusted,layers,kind)
        force = driver.copy()
        if name in ("zero","tiny"):
            force[:,1:] *= 0 if name == "zero" else 1e-12
        y = simulate(net,CLOCKS,force,switch,.5 if name=="half_step" else 1.)
        info = movement(net,y)
        if name == "full":
            full = y
            summary["parameters"] = mechanism_summary(meta,chrom,clocks,net,switch)
            summary["dimensions"] = dict(genes=len(net.genes),signal=len(net.nodes),clamps=4,
                signed=int(net.direct.sum()),peer=int((net.support>0).sum()),
                demand=int((net.w>0).sum()),stored_states=5*len(net.genes)+2*len(net.nodes)-4)
        info["difference"] = {k:float(np.max(abs(v-full[k]))) for k,v in y.items()}
        info["difference_from_625"] = {k:float(np.max(abs(y[k]-v))) for k,v in old.items()}
        if name == "zero" and (max(info["peak"].values()) > 1e-11
                               or np.max(abs(y["free"] - .25)) > 1e-11):
            raise ArithmeticError("Unforced equilibrium drift")
        if name == "unlimited":
            info["resource_discrepancy"] = None
        elif info["resource_discrepancy"] > 1e-11:
            raise ArithmeticError("Resource imbalance")
        summary["modes"][name] = info
        path = dest/(name+".npz")
        packet = dict(genes=net.genes,nodes=net.nodes,minutes=CLOCKS,**y)
        with path.open("xb") as stream:
            np.savez_compressed(stream, **packet)
        with np.load(path) as archive:
            for k,v in packet.items():
                np.testing.assert_array_equal(archive[k],v)
        summary["files"][path.name] = digest(path)
        print(name,round(time.monotonic()-start,2),info["states_moving"],
              info["peak"]["rna"],info["peak"]["protein"],flush=True)

    if any(digest(REPO/k)!=v for k,v in code.items()):
        raise ValueError("Changed program during issuance")
    with (dest/"issued.json").open("x") as stream:
        json.dump(summary,stream,indent=2,allow_nan=False)
    print("Issued",digest(dest/"issued.json"),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cell","atlas","legacy","chromatin","stability","dest"):
        parser.add_argument(key,type=Path)
    request = vars(parser.parse_args())
    sys.addaudithook(guard(trusted_paths(**request)))
    issue(**request)
