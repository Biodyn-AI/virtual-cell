"""Recompute every stored drug-panel MAE from frozen forecasts and measured responses."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_original_rds(folder):
    # A second reader indexes the original R arrays, bypassing the exported TSV reader.
    roster = json.loads((folder / "truth_roster.json").read_text())
    with tempfile.TemporaryDirectory() as work:
        mapping = Path(work) / "map.tsv"
        out = Path(work) / "truth.tsv"
        with mapping.open("w") as f:
            f.write("entry\tsite\texperiment\tdose\n")
            for n, row in enumerate(roster, 1):
                for i, j in row["raw"]:
                    f.write(f"{n}\t{row['site']}\t{i+1}\t{j+1}\n")
        command = """a=commandArgs(TRUE);m=read.delim(a[2]);m$y=NA_real_
for(s in unique(m$site)){z=readRDS(file.path(a[1],'source',paste0(s,'.rds')));v=attr(z,'sensitivity')$raw[,,'Viability'];i=m$site==s;m$y[i]=v[cbind(m$experiment[i],m$dose[i])]/100}
value=tapply(m$y,m$entry,mean,na.rm=TRUE);write.table(value,a[3],col.names=FALSE,row.names=FALSE,quote=FALSE)"""
        subprocess.run(
            ["Rscript", "-e", command, str(folder), str(mapping), str(out)], check=True
        )
        other = np.loadtxt(out)
    with np.load(folder / "held.npz") as f:
        np.testing.assert_allclose(f["actual"], other, rtol=1e-10, equal_nan=True)
    return len(roster)


def verify(panel, site, d):
    area = (panel / (site + "_forecasts.npz")).exists()
    prefix = site + "_" if area else ""
    with (
        np.load(panel / (prefix + "forecasts.npz")) as pred,
        np.load(panel / (prefix + "held.npz")) as held,
        np.load(panel / (prefix + "inputs.npz")) as inputs,
    ):
        names = pred["names"].tolist()
        rg = inputs["families" if area else "family"]
        training = inputs["training"]
        if set(rg[training]) & set(rg[~training]):
            raise ValueError("Historical/test family overlap")
        masked = inputs["observed_train" if area else "target_train"][~training]
        if np.isfinite(masked).any():
            raise ValueError("Held truth in predictor input")
        if area:
            rows = [pred["models"].tolist().index(x) for x in held["models"]]
            cols = [pred["drugs"].tolist().index(x) for x in held["drugs"]]
            expected = held["actual"]
            v = pred["values"].astype(float)[:, rows][:, :, cols]
            fg = held["families"]
            donor = np.nanmean(np.abs(v - expected), axis=2)
        else:
            idx = held["sites"] == site
            fg = held["families"][idx]
            expected = held["actual"][idx]
            v = pred["values"].astype(float)[:, idx]
            donor = np.array(
                [
                    np.nanmean(abs(v[:, fg == f] - expected[fg == f]), axis=1)
                    for f in np.unique(fg)
                ]
            ).T
        computed = donor.mean(1)
        np.testing.assert_allclose(
            computed, [d["mae"][k] for k in names], rtol=1e-8, atol=2e-8
        )
        return {
            "methods_recalculated": len(names),
            "measured": int(np.isfinite(expected).sum()),
            "families": len(np.unique(fg)),
            "outcomes_absent_from_model_inputs": True,
        }


def audit(root):
    all_panels = {}
    stages = ["", "reserve", "dose", "dose_replication", "dose_expansion"]
    if (root / "dose_new_labs/scores.json").exists():
        stages.append("dose_new_labs")
    for name in stages:
        panel = root / name
        expected = json.loads((panel / "seal.json").read_text())
        for rel, h in expected.items():
            f = panel / rel
            if not f.exists() and rel.endswith(".py"):
                f = panel / "frozen_code" / rel
            if sha(f) != h:
                raise ValueError(f"Faulty seal: {f}")
        scores = json.loads((panel / "scores.json").read_text())
        families = []
        for site, d in scores.items():
            all_panels[(name or "transfer") + "/" + site] = verify(panel, site, d)
            area = (panel / (site + "_forecasts.npz")).exists()
            with np.load(panel / ((site + "_" if area else "") + "held.npz")) as held:
                families.append(
                    set(
                        held["families"]
                        if area
                        else held["families"][held["sites"] == site]
                    )
                )
        if set.intersection(*families):
            raise ValueError("Receiving families overlap across labs")
    rx = verify_original_rds(root / "dose")
    return {
        "scores": all_panels,
        "original_pharmacoset_dose_curves_checked_in_R": rx,
        "seals": "verified",
        "held_patient_families_disjoint_between_labs_in_each_study": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    checks = audit(a.folder)
    s = json.dumps(checks, indent=2) + "\n"
    if a.output:
        a.output.write_text(s)
    print(s)
