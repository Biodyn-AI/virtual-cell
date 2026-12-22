"""Check the independently frozen published baseline and summarize the prespecified endpoints."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from external_rna_v2 import PRIMARY, SCREENS, identity_statistics, paired_interval, row_error, sha


def review(root, out):
    saved=json.loads((root/"scores.json").read_text())
    pub=json.loads((root/"frozen/published_seal.json").read_text())
    if saved["seal_sha256"]!=pub["frozen_primary"]:
        raise ValueError("Published comparator is for a different registered comparison")
    out.mkdir(exist_ok=True,parents=True)
    summary={}
    for name in SCREENS:
        original=saved["scores"][name]
        path=root/"frozen"/(name+"_published.npz")
        if sha(path)!=pub["predictions"][name]:
            raise ValueError("Published numerical forecast was changed")
        with np.load(path) as comp,np.load(root/"test"/(name+".npz")) as obs,np.load(root/"frozen"/(name+"_forecasts.npz")) as bank:
            if not (np.array_equal(comp["targets"],obs["targets"]) and np.array_equal(comp["genes"],bank["genes"])):
                raise ValueError("Mismatched published axes")
            ix={g:i for i,g in enumerate(obs["genes"])}
            y=obs["effect"][:,[ix[g] for g in comp["genes"]]]
            fore=comp["prediction"].astype(float)
            own=bank[PRIMARY].astype(float)
        e=row_error(y,fore)
        margin,leave=identity_statistics(y,fore)
        ours,our_leave=identity_statistics(y,own)
        errors=row_error(y,own)
        np.testing.assert_allclose(errors.mean(),original["metrics"][PRIMARY]["mae"],rtol=1e-6)
        gain=ours.mean()-margin.mean();jack=our_leave-leave;n=len(jack)
        se=np.sqrt((n-1)/n*np.sum((jack-jack.mean())**2))
        original["metrics"]["published_liu_bilinear"]=dict(mae=float(e.mean()),identity=float(margin.mean()),
            mae_gain_primary_95=paired_interval(e-errors),identity_gain_primary_95=[float(gain-1.96*se),float(gain+1.96*se)],
            target_mae=e.tolist(),target_margin=margin.tolist())
        metrics={k:{key:v for key,v in m.items() if key not in ('target_mae','target_margin')}
                 for k,m in original["metrics"].items()}
        competitors={k:v for k,v in metrics.items() if k!=PRIMARY}
        summary[name]=dict(targets=n,genes=original["genes"],minimum_observed_genes=original["minimum_observed_genes"],
            best_error_competitor=min(competitors,key=lambda k:competitors[k]["mae"]),
            best_identity_competitor=max(competitors,key=lambda k:competitors[k]["identity"]),methods=metrics)
    (out/"external_rna_v2_scores.json.gz").write_bytes(gzip.compress(json.dumps(saved,separators=(',',':')).encode(),mtime=0))
    (out/"external_rna_v2_summary.json").write_text(json.dumps(summary,indent=2))
    return summary


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path);cli.add_argument("output",type=Path)
    args=cli.parse_args()
    for name,row in review(args.root,args.output).items():
        me=row["methods"][PRIMARY];a=row["best_error_competitor"];b=row["best_identity_competitor"]
        print(name,"ours",round(me["mae"],7),round(me["identity"],5),
              "best error",a,round(row["methods"][a]["mae"],7),row["methods"][a]["mae_gain_primary_95"],
              "best identity",b,round(row["methods"][b]["identity"],5),row["methods"][b]["identity_gain_primary_95"])
