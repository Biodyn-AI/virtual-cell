"""Seal source-code Liu baselines on untouched induced-pluripotent target identities."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from competitive_arc_reference import DEV, upstream
from competitive_crispri import dump,load


def fit(raw,development,splits,out):
    registry=load(raw/"axis.json.gz")
    genes,targets=registry["genes"],registry["targets"]
    split=json.loads(splits.read_text())["splits"];test=split["test"]
    if (set(test)&set(split["development"])) or (set(test)&set(split["validation"])):
        raise ValueError("Held target identities leaked into development")
    linear=upstream(raw,"linear");weighted=upstream(raw,"weighted")
    matrices={};report={}
    for name in ("nour","feng_genome"):
        path=development/(name+".npz")
        with np.load(path) as source:
            if source["split"].item()!="development" or genes!=source["genes"].tolist() or targets!=source["targets"].tolist():
                raise ValueError("Expected aligned development matrix")
            table=pd.DataFrame(source["effect"],index=targets,columns=genes)
        if table.loc[test].notna().any().any():raise ValueError("Test outcomes present in a training source")
        train=[t for t in split["development"] if table.loc[t].notna().any()]
        selected=table.loc[train].notna().any(axis=0);cols=table.columns[selected]
        recipient=table.loc[train,cols].copy()
        donors={}
        for d in (*DEV,"H1"):
            filename="h1_evaluation.npz" if d=="H1" else "effect_"+d+".npz"
            with np.load(raw/filename) as archive:
                donors[d]=pd.DataFrame(archive["effect"][:,selected.to_numpy()],index=targets,columns=cols)
        def keep(method,pred):
            matrices[name+"_"+method]=np.nan_to_num(pred.reindex(columns=genes).to_numpy(np.float32),nan=0.)
        keep("training",linear.linear_from_training(recipient,train,test))
        r={"n_train":len(train),"n_measured_genes":len(cols),"n_test_identities":len(test),
           "n_test_targets_in_gene_axis":len(set(test)&set(cols))}
        for tier,keys in (("four",DEV),("five",(*DEV,"H1"))):
            donors_used={k:donors[k] for k in keys}
            frames=dict(donors_used,recipient=recipient)
            emb=linear.perturbation_embedding(frames,"recipient",linear.K_PERT)
            keep("other_"+tier,linear.linear_from_other_screens(frames,"recipient",train,test,emb))
            weights=weighted.screen_weights(recipient,donors_used,())
            keep("weighted_"+tier,weighted.weighted_prediction(donors_used,recipient,test,weights))
            r[tier+"_weights"]=weights
        report[name]=r
    matrices.update(targets=np.array(test),genes=np.array(genes))
    np.savez_compressed(out,**matrices)
    report["sha256"]=hashlib.sha256(out.read_bytes()).hexdigest()
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("raw","development","splits","out","seal"):p.add_argument(n,type=Path)
    a=p.parse_args();dump(a.seal,fit(a.raw,a.development,a.splits,a.out))
