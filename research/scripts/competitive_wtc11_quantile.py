"""Freeze a secondary H1 conditional-median response from KOLF-only WTC-11 donor forecasts."""
import argparse
from pathlib import Path
import numpy as np

from competitive_arc_reference import digest
from competitive_arc_reference_predict import predict
from competitive_crispri import dump,load
from competitive_median import directions
from competitive_quantile import intensity
from predict_competitive_quantile import forecast


def absolute(fit,signature,targets):
    breadth=intensity(signature,fit["location"],fit["scale"])
    conditional=fit["intercept"]+fit["signed"]*signature+fit["common"]*breadth
    mean=np.maximum(0.,fit["center"]+float(fit["gain"])*(conditional-fit["center"]))
    index={g:i for i,g in enumerate(fit["genes"].tolist())}
    for row,t in enumerate(targets):
        if t in index:
            j=index[t];mean[row,j]=fit["control"][j]*float(fit["retention"])
    return mean.astype(np.float32)


def freeze(donors,primary_seal,quantile,quantile_seal,tail,plan,out,receipt):
    primary=load(primary_seal);fitted=load(quantile_seal)
    if digest(donors)!=primary["donors"] or digest(quantile)!=fitted["model_sha256"]:
        raise ValueError("The donor or prior conditional-median seal has changed")
    if digest(tail)!="a05c441c0700f9ce55b182d0b4b81494f1c3f0a08c5c7690385b6b9a61029816":
        raise ValueError("The original donor-direction fit changed")
    with np.load(donors) as source,np.load(quantile) as fit,np.load(tail) as direction_model:
        targets=source["targets"].tolist();genes=source["genes"].tolist()
        if targets!=primary["targets"] or genes!=fit["genes"].tolist() or genes!=direction_model["genes"].tolist():
            raise ValueError("The primary and secondary model axes differ")
        delta=predict(direction_model,{"nour":source["nour"]},targets)["delta"]
        means=absolute(fit,directions(delta,direction_model),targets)
        known=[i for i,t in enumerate(targets) if t in set(genes)]
        reference=forecast(fit,direction_model,delta[known],[targets[i] for i in known])
        np.testing.assert_array_equal(means[known],reference)
        np.savez_compressed(out,targets=np.array(targets),genes=np.array(genes),conditional=means-fit["control"])
    dump(receipt,dict(secondary=True,targets=targets,genes=len(genes),portable_exact_matches=len(known),
                      outside_gene_axis=[t for t in targets if t not in set(genes)],forecast_sha256=digest(out),
                      primary_forecasts_sha256=primary["forecasts"],primary_seal_sha256=digest(primary_seal),
                      donor_sha256=digest(donors),quantile_sha256=digest(quantile),tail_sha256=digest(tail),
                      selected=fitted["selected"],preregistration_sha256=digest(plan)))
    print(digest(out),len(targets),len(genes),len(known),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("donors","primary_seal","quantile","quantile_seal","tail","plan","out","receipt"):cli.add_argument(k,type=Path)
    freeze(**vars(cli.parse_args()))
