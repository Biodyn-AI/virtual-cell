"""Compare held-out full-panel differential expression for frozen simulated H1 cells."""
import argparse
from pathlib import Path

import numpy as np
import polars as pl

from competitive_arc_reference import digest
from competitive_arc_reference_pds import Profiles, published
from competitive_crispri import dump, load
from competitive_de_rank_score import frame
from competitive_luan import assay, index
from competitive_luan_des import ANCHORS, official_functions
from competitive_population_render import LAWS


def aggregate(values, operators):
    parts = [operators["_calc_norm_by_one"](values[k], ANCHORS[k]) for k in ("des", "pds")]
    parts.append(operators["_calc_norm_by_zero"](values["mae"], ANCHORS["mae"]))
    return np.maximum(0, parts).mean(axis=0)


def selection(scores, variable=False):
    candidates = [m for m in scores if not variable or not m.endswith("_tiled")]
    return max(candidates, key=lambda m: (scores[m]["aggregate"], scores[m]["des"], -LAWS.index(m.split("_")[1])))


def paired(first, second, rng_indices, operators):
    def summarize(metrics, draws=False):
        return {k: np.asarray(v)[rng_indices].mean(axis=1) if draws else np.mean(v) for k, v in metrics.items()}
    a = summarize(first); b = summarize(second)
    a_boot = summarize(first, True); b_boot = summarize(second, True)
    return dict(des=float(a["des"] - b["des"]), aggregate=float(aggregate(a, operators) - aggregate(b, operators)),
                des_interval=np.quantile(a_boot["des"]-b_boot["des"], [.025, .975]).tolist(),
                aggregate_interval=np.quantile(aggregate(a_boot, operators)-aggregate(b_boot, operators), [.025, .975]).tolist())


def score(split, bank, predicted, gold, meanfile, source, out, choose, correction=None, luan_des=None, luan_bulk=None, predicted_precision=None, fixed_rule=None):
    if pl.__version__ != "2.0.0":
        raise ValueError("Historical operator requires pinned Polars 2.0.0")
    with np.load(predicted) as pred, np.load(bank) as fixed, np.load(gold) as real:
        targets = fixed[split+"_targets"].tolist(); genes = fixed["genes"].tolist()
        methods = pred["methods"].tolist(); fingerprint = digest(bank)
        if pred["targets"].tolist()!=targets or pred["genes"].tolist()!=genes or fingerprint!=pred["sha256"].item():
            raise ValueError("Population run and frozen mean bank differ")
        control, actual, original_n, scale = assay(meanfile, targets, genes)
        if not np.array_equal(original_n[1:],fixed[split+"_counts"]):
            raise ValueError("Simulated and original group sizes differ")
        ix = np.ix_(index(real["targets"], targets), index(real["genes"], genes))
        if split == "test":
            locked = load(choose)
            expected = {locked["winner"],locked["variable"],locked["variable"].split("_")[0]+"_tiled"}
            if set(methods)!=expected or locked["sha256"]!=fingerprint:
                raise ValueError("Population runs differ from validation selection")
            real_p = real["p_real"]
            with np.load(correction) as patch:
                real_p.ravel()[patch["i_real"]] = patch["p_real"]
            real_fc = real["fc_real"]
        else:
            real_p, real_fc = real["p"], real["fc"]
        true_de = frame(real_p[ix],real_fc[ix],targets,genes)
        pds = published(source)
        per_target = {}; summary = {}; gains = {}
        with official_functions(source) as (types, metric, operators):
            for method in methods:
                name = method.split("_")[0]; pred_mean = fixed[split+"_"+name]
                pred_p = pred["p_"+method]
                if predicted_precision is not None:
                    with np.load(predicted_precision) as patch:
                        pred_p.ravel()[patch["i_"+method]] = patch["p_"+method]
                de = types.initialize_de_comparison(true_de, frame(pred_p,pred["fc_"+method],targets,genes))
                overlap = metric.de_overlap_metric(de,k=None,metric="overlap",fdr_threshold=.05,sort_by=types.DESortBy.ABS_FOLD_CHANGE)
                ranks = pds(Profiles(actual-control,pred_mean-fixed["control"],targets,genes),metric="l1",exclude_target_gene=True)
                per_target[method] = dict(des=[overlap[t] for t in targets],pds=[ranks[t] for t in targets],
                                          mae=np.abs(pred_mean-actual).mean(axis=1).tolist())
                s = {k:float(np.mean(v)) for k,v in per_target[method].items()}
                s["aggregate"] = float(aggregate(s,operators))
                summary[method] = s
                print(method, s, flush=True)
            if split == "validation":
                if fixed_rule and set(methods)!={fixed_rule,fixed_rule.split("_")[0]+"_tiled"}:
                    raise ValueError("Prespecified composition expects only one variable model and its matched constant")
                locked = dict(winner=fixed_rule or selection(summary),variable=fixed_rule or selection(summary,True),sha256=fingerprint,
                              validation_sha256=digest(predicted),targets=targets)
                dump(choose, locked)
            else:
                reference = load(luan_des); original = load(luan_bulk)
                if targets!=reference["targets"] or targets!=original["targets"]:
                    raise ValueError("Published profile axes differ")
                base = {locked["variable"].split("_")[0]+"_tiled":per_target[locked["variable"].split("_")[0]+"_tiled"]}
                for key in ("Luan_V5","centered_tail"):
                    mean_key = key if key=="Luan_V5" else "centered_tail_nonnegative"
                    base[key] = dict(des=reference["methods"][key]["per_target_des"],
                                     pds=original["metrics"][mean_key]["pds"],mae=original["metrics"][mean_key]["mae"])
                draws = np.random.default_rng(31937).integers(len(targets),size=(5000,len(targets)))
                gains = {m:{k:paired(per_target[m],v,draws,operators) for k,v in base.items()}
                         for m in sorted({locked["winner"],locked["variable"]})}
        dump(out, dict(split=split, targets=targets, genes=len(genes), counts=original_n.tolist(), scale=scale,
                       means_sha256=fingerprint,prediction_sha256=digest(predicted),
                       precision_sha256=digest(predicted_precision) if predicted_precision is not None else None,selection=locked,
                       per_target=per_target,summary=summary,paired=gains,mean_errors=dict(zip(methods,pred["mean_errors"].tolist())),
                       fallbacks=dict(zip(methods,pred["fallbacks"].tolist()))))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split",choices=("validation","test"))
    for key in ("bank","predicted","gold","meanfile","source","out","choose"):
        cli.add_argument(key,type=Path)
    for key in ("correction","luan_des","luan_bulk","predicted_precision"):
        cli.add_argument("--"+key.replace("_","-"),dest=key,type=Path)
    cli.add_argument("--fixed-rule")
    score(**vars(cli.parse_args()))
