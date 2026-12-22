"""Issue one-step Chronos forecasts for the three observed twelve-hour nuclear counts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from repeat_dense_growth_fit import save_parts
from repeat_native_growth_history import CLOCKS


def estimate(pipeline, name, counts, peer_groups):
    rows = len(counts)
    logged = np.log2(counts + 1)
    output = {}
    for coupled in (True, False):
        groups = [np.asarray(index) for index in peer_groups] if coupled else [np.array([i]) for i in range(rows)]
        for scale, values in (("count",counts),("log",logged)):
            issued = pipeline.predict([values[index].astype("float32") for index in groups],
                                      prediction_length=1, batch_size=64, cross_learning=False)
            for summary in ("median","central_mean"):
                levels = [i for i,q in enumerate(pipeline.quantiles) if q==.5 or (summary=="central_mean" and .1<=q<=.9)]
                forecast = np.full(rows,np.nan)
                for index, result in zip(groups,issued,strict=True):
                    value = np.asarray(result)[:,levels,0].mean(axis=1)
                    forecast[index] = np.log2(np.maximum(0,value)+1) if scale=="count" else value
                output[f"{name}/{'coupled' if coupled else 'individual'}/{scale}/{summary}"]=forecast-logged[:,-1]
    return output


def issue(stage, panel, engine, weights):
    import torch
    from chronos import Chronos2Pipeline, Chronos3Pipeline
    torch.set_num_threads(2)
    cls={"chronos2":Chronos2Pipeline,"chronos3":Chronos3Pipeline}[engine]
    pipeline=cls.from_pretrained(str(weights),local_files_only=True,device_map="cpu",dtype=torch.float32)
    rows=pd.read_csv(stage/"receiving"/(panel+".csv"),dtype={"date":str})
    groups=rows.groupby(["date","line"],sort=False).indices.values()
    output=estimate(pipeline,engine,rows[CLOCKS].to_numpy(float),groups)
    save_parts(stage/"parts"/f"{panel}_{engine}.npz",rows.group_id,output)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",type=Path); cli.add_argument("panel")
    cli.add_argument("engine",choices=("chronos2","chronos3")); cli.add_argument("weights",type=Path)
    p=cli.parse_args()
    issue(p.stage,p.panel,p.engine,p.weights)
