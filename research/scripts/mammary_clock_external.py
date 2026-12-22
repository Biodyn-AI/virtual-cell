"""Read selected Arora full-cycle DHB traces and score frozen Min forecasts."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from lineage_clock import load, save
from rb_cdk2_cross_lab import interpolate
from rb_inheritance_transfer import metrics
from rb_lineage_division import AGES


FILES = {"inc":"mcf10_cdk2inc_20cells.csv", "emerge":"mcf10_cdk2emerg_20cells.csv",
         "low":"mcf10_cdk2low_20cells.csv"}
FRAMES_PER_HOUR = 5


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def window(signal, end, positive=False, frames_per_hour=5):
    recent = signal[max(0,end-frames_per_hour+1):end+1]
    keep = np.isfinite(recent)
    if positive:
        keep &= recent > 0.
    n = int(keep.sum())
    return (float(np.median(recent[keep])) if n >= 3 else None), n


def landmark(signal, ident, group, age, end_frame, shift, frames_per_hour=5):
    frame = int(age*frames_per_hour)
    if frame >= end_frame+shift:
        return None
    level, finite = window(signal,frame,frames_per_hour=frames_per_hour)
    prior, prior_n = window(signal,frame-3*frames_per_hour,frames_per_hour=frames_per_hour)
    positive, pos_n = window(signal,frame,positive=True,frames_per_hour=frames_per_hour)
    return {"id":ident,"group":group,"age":age,"cdk2":level,"cdk2_prior":prior,
            "current_valid_n":finite,"prior_valid_n":prior_n,"positive_cdk2":positive,
            "positive_valid_n":pos_n, "event":bool(end_frame+shift <= frame+6*frames_per_hour)}


def read_source(file, group, retinal=False):
    with file.open(encoding="utf-8-sig",newline="") as stream:
        rows = list(csv.reader(stream))
    first = next(i for i,r in enumerate(rows) if r and r[0]=="Cell")
    meta = {r[0]:r[1] for r in rows[:first] if len(r)>=2 and r[1]}
    cadence, label, step = ("20 minutes","RPE hTERT",20) if retinal else ("12 min","MCF10A",12)
    if meta["Time interval"] != cadence or meta["PMID"] != "28514656" or meta["Cell Line"] != label:
        raise ValueError(f"Unexpected source metadata in {file.name}")
    cells,species,features = rows[first:first+3]
    values = rows[first+3:]
    times = np.array([int(r[0]) for r in values])
    if not np.array_equal(times, np.arange(len(times))*step):
        raise ValueError("Irregular or relabeled source clock")
    traces = []
    for cell in sorted(set(cells[1:])):
        ix = [i for i,name in enumerate(cells) if name == cell]
        if [(species[i],features[i]) for i in ix] != [("DHB-Venus","CDK Activity"),("mCherry-BP1","Foci #")]:
            raise ValueError(f"Unpaired source features: {group}/{cell}")
        signal, foci = (np.array([float(r[i]) if r[i] else np.nan for r in values]) for i in ix)
        hit, foci_hit = np.flatnonzero(np.isfinite(signal)), np.flatnonzero(np.isfinite(foci))
        if len(hit)==0 or len(foci_hit)==0 or hit[0]!=0 or foci_hit[0]!=0 or hit[-1]!=foci_hit[-1]:
            raise ValueError(f"Mismatched reporter clock: {group}/{cell}")
        end = int(hit[-1])
        # Paired raw features disambiguate a reused short ID or an accidentally
        # re-deposited participant. Trim only the trailing NaN padding.
        fingerprint = hashlib.sha256(np.stack((signal[:end+1],foci[:end+1])).astype("<f8").tobytes()).hexdigest()
        selection = float(np.nanmedian(signal[(times >= 300) & (times <= 360)]))
        low, high = (.05,.25) if retinal else (.1,.35)
        condition = selection > high if group == "inc" else selection < low if group == "low" else low <= selection <= high
        traces.append((signal,{"id":f"{group}/{cell}","source_id":cell,"group":group,
                                "end_frame":end,"end_hours":end/(60//step),"finite_joint_frames":len(np.intersect1d(hit,foci_hit)),
                                "rows_until_end":end+1,"selection_signal":selection,
                                "matches_published_group_cutoff":bool(condition),"fingerprint":fingerprint}))
    return traces


def prepare(raw, retinal=False):
    shifts = {s:[] for s in [-1,0,1]}
    cells, aliases, seen = [], {}, {}
    files = {g:n.replace("mcf10_","rpehtert_") for g,n in FILES.items()} if retinal else FILES
    fp_hour = 3 if retinal else FRAMES_PER_HOUR
    for group,name in files.items():
        for signal,cell in read_source(raw/name,group,retinal):
            fingerprint = cell["fingerprint"]
            if fingerprint in seen:
                previous = seen[fingerprint]
                if previous["group"] != group:
                    raise ValueError("Identical cell deposited under different reporter groups")
                aliases[cell["id"]] = previous["id"]
                continue
            seen[fingerprint] = cell
            cells.append(cell)
            for s, rows in shifts.items():
                for age in AGES:
                    row = landmark(signal,cell["id"],group,age,cell["end_frame"],s,fp_hour)
                    if row:
                        row["end_hours"] = (cell["end_frame"]+s)/fp_hour
                        rows.append(row)
    return {"source_sha256":{n:sha(raw/n) for n in files.values()},"cells":cells,"exact_duplicate_aliases":aliases,"rows":shifts[0],
            "alternate_labels":{"minus_one":shifts[-1],"plus_one":shifts[1]}}


def interval_probability(law,age):
    times = np.asarray(law["times"])
    mass = np.asarray(law["event_mass"])
    survival = mass[times>age].sum()+law["tail"]
    return float(mass[(times>age)&(times<=age+6)].sum()/survival) if survival > 1.e-12 else .5


def score_rows(rows, fit, law, positive_only=False):
    level_key = "positive_cdk2" if positive_only else "cdk2"
    use = [r for r in rows if r[level_key] is not None]
    ages = np.array([r["age"] for r in use])
    levels = np.array([r[level_key] for r in use])
    y = np.array([r["event"] for r in use], bool)
    pred = interpolate(ages,levels,fit["coefficients"])
    base = np.array([interval_probability(law,a) for a in ages])
    pred["complete_intervals"] = base
    pred["complete_intervals_CDK2"] = expit(logit(np.clip(base,1.e-8,1.-1.e-8))+logit(pred["age_interaction"])-logit(pred["age_known"]))
    def by(mask):
        return {"n":int(mask.sum()),"events":int(y[mask].sum()),
                "metrics":{k:metrics(y[mask],p[mask]) for k,p in pred.items()}}
    all_rows = by(np.ones(len(y),bool))
    group = np.array([r["group"] for r in use])
    by_age = {str(a):by(ages==a) for a in sorted(set(ages))}
    by_class = {g:by(group==g) for g in FILES}
    ids = np.array([r["id"] for r in use])
    contrib = (pred["age_known"]-y)**2-(pred["age_interaction"]-y)**2
    # Resample complete identities within their release strata. IDs are never
    # treated as acquired independent experimental wells or biological replicates.
    cells = sorted(set(ids))
    errors = {k:np.array([np.mean((v[ids==c]-y[ids==c])**2) for c in cells]) for k,v in pred.items()}
    rng = np.random.default_rng(28514656)
    draws_gains, draws_n = [], []
    for g in FILES:
        members = [c for c in cells if c.startswith(g+"/")]
        sums = np.array([contrib[ids==c].sum() for c in members])
        counts = np.array([(ids==c).sum() for c in members])
        picks = rng.integers(0,len(members),size=(2000,len(members)))
        draws_gains.append(sums[picks].sum(axis=1))
        draws_n.append(counts[picks].sum(axis=1))
    return {"all":all_rows,"by_age":by_age,"by_group":by_class,
            "within_age_means":{k:{m:float(np.mean([v["metrics"][k][m] for v in by_age.values() if v["metrics"][k][m] is not None]))
                                    for m in ("auc","brier")} for k in pred},
            "equal_group_brier":{k:float(np.mean([v["metrics"][k]["brier"] for v in by_class.values()])) for k in pred},
            "equal_cell_brier":{k:float(v.mean()) for k,v in errors.items()},
            "brier_gain_bootstrap_interval":np.quantile(np.sum(draws_gains,axis=0)/np.sum(draws_n,axis=0),[.025,.975]).tolist(),
            "row_predictions":[{**{k:r[k] for k in ("id","group","age","event")},"probabilities":{k:float(v[i]) for k,v in pred.items()}}
                               for i,r in enumerate(use)]}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    modes=cli.add_subparsers(dest="mode",required=True)
    mode=modes.add_parser("prepare")
    mode.add_argument("raw",type=Path);mode.add_argument("out",type=Path)
    mode.add_argument("--retinal",action="store_true")
    mode=modes.add_parser("score")
    for k in ("ledger","fit","clock","out"):
        mode.add_argument(k,type=Path)
    a=cli.parse_args()
    if a.mode=="prepare":
        save(a.out,prepare(a.raw,a.retinal))
    else:
        ledger,fit=load(a.ledger),load(a.fit)
        law=load(a.clock)["laws"]["IMT_WT_complete"]
        scores={"primary":score_rows(ledger["rows"],fit,law),
                "positive_only":score_rows(ledger["rows"],fit,law,True),**{
                k:score_rows(v,fit,law) for k,v in ledger["alternate_labels"].items()}}
        save(a.out,{"scores":scores,"sha256":{p.name:sha(p) for p in (a.ledger,a.fit,a.clock)}})
