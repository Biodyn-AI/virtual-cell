"""Freeze the published Liu cross-screen bilinear algebra on the direct-target-excluded panel."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd

from external_rna_v2 import SCREENS, sha


def original(path):
    if sha(path)!="dffe36ca42352c241a700ca3f493a031546efeadc864af123d8fafb8df499b9a":
        raise ValueError("Released linear.py checksum mismatch")
    s=importlib.util.spec_from_file_location("liu_external_rna_linear",path)
    m=importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def main(folder, published_path):
    m=original(published_path)
    receipt={}
    with np.load(folder/"development/source.npz") as d:
        genes=d["genes"].tolist()
        donor=pd.DataFrame(d["effect"],index=d["targets"],columns=genes)
    for screen in SCREENS:
        with np.load(folder/"frozen"/(screen+"_fit.npz")) as fit,np.load(folder/"frozen"/(screen+"_forecasts.npz")) as forecast:
            axis=fit["genes"].tolist();train=fit["train_targets"].tolist();test=forecast["targets"].tolist()
            training=pd.DataFrame(fit["y"],index=train,columns=axis)
        source=donor.loc[:,axis]
        # Every held target has an actual donor profile. The global direct-target exclusion
        # makes the entry point's target-in-output guard inappropriate for this assay.
        # Call the unmodified published embedding and ridge solver on those measured inputs.
        emb=m.perturbation_embedding({"source":source},screen,m.K_PERT)
        y=m._training_matrix(training,train)
        a=m.gene_embedding(y,axis,m.K_PERT).to_numpy()
        b=emb.loc[train].to_numpy().T
        k,center=m._solve_bilinear_ridge(y,a,b,m.RIDGE_ALPHA)
        pred=((a@k)@emb.loc[test].to_numpy().T).T+center
        path=folder/"frozen"/(screen+"_published.npz")
        np.savez_compressed(path,genes=axis,targets=test,prediction=pred.astype("f4"))
        receipt[screen]=sha(path)
    return dict(published_file_sha256=sha(published_path),project_runner_sha256=sha(Path(__file__)),
                frozen_primary=sha(folder/"frozen/seal.json"),predictions=receipt)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("published",type=Path)
    a=p.parse_args()
    dest=a.folder/"frozen/published_seal.json"
    dest.write_text(json.dumps(main(a.folder,a.published),indent=2))
