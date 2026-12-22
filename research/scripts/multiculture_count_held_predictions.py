"""Verify that the ordinary triple-response entry point reproduces each held benchmark."""
import argparse
import gzip
import json
from pathlib import Path

from multiculture_count_combination import run_block,source_curves
from multiculture_count_predict import COMPONENTS,predict


def load(path):
    with gzip.open(path) as f:return json.load(f)


def check(results):
    curves,_=source_curves(load(results/"multiculture_count_mclean.json.gz"))
    arm="EGF_OSM_TGFB"
    stored=load(results/"multiculture_count_combination_scores.json.gz")["conditions"][arm]
    extra=load(results/"multiculture_count_validation_scores.json.gz")["combinations"][arm]
    examples=[]
    for score in [*stored.values(),extra]:
        for r in score["rows"]:
            g=r["group"];h=r["hour"]
            ticks=(h-6,h-4,h-2,h)
            donors={}
            for key in COMPONENTS:
                for name,values in curves[key].items():
                    if run_block(name)!=run_block(g):
                        donors.setdefault(run_block(name),{})[key]=[values[t] for t in (*ticks,h+6)]
            doc=dict(origin=h,held_run=run_block(g),target_prefix=[curves[arm][g][t] for t in ticks],donor_runs=donors)
            actual=predict(doc)["total_count"]
            if abs(actual-r["predictions"]["subset_curve_mixture"])>1e-9:
                raise ValueError("Public predictor differs from the frozen held forecast")
            examples.append(doc)
    return examples


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results",type=Path)
    cli.add_argument("--example",type=Path,help="Write a real decision-time input for the public predictor")
    a=cli.parse_args()
    examples=check(a.results)
    print(len(examples),"held forecasts reproduced")
    if a.example:a.example.write_text(json.dumps(examples[0],sort_keys=True)+"\n")
