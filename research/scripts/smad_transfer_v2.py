"""Train and export acute MCF10A TGFβ forecasts using donor-laboratory response curves."""
import argparse
import gzip
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np

from forecast_tgfb_smad_rna import exponential_response

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FILES = ["tgfb_smad_donor_forecast_0.5", "tgfb_smad_freiburg_rna", "tgfb_smad_iowa_boston_rna",
         "nci_smad_ablation_scores", "tgfb_smad_freiburg_delay_forecasts"]
DOSES = {"Hartmann":100., "Freiburg":200., "Iowa":200., "Boston":400., "NCI":200.}
DELAYS = [0,120,480]
AMPLITUDES = [0., .25, .5, .75, 1.]
DISPERSIONS = [0.,1.,4.]
PRIMARY = "multilab_kinetic"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    with gzip.open(path,"rt") as f:
        return json.load(f)


def save(path, obj):
    content=json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",",":")).encode()
    path.write_bytes(gzip.compress(content,mtime=0))


def sources():
    donor, freiburg, ib, nci, old_delayed = [load(RESULTS/(n+".json.gz")) for n in FILES]
    genes=sorted(donor["genes"])
    records={lab:{} for lab in DOSES}
    records["Hartmann"] = {g: dict(zip(donor["donor_minutes"],r["donor"]["log2"][1]))
                for g,r in donor["genes"].items() if r["donor"] and r["donor"]["eligible"]}
    def add(lab, measurements):
        for g,r in measurements.items():
            records[lab].setdefault(g,{}).update({int(t):float(np.mean(values)) for t,values in r["observed"].items()})
    add("Freiburg",freiburg["scores"]["median_ratio"]["summary"]["genes"])
    for key,v in ib["assessments"].items():
        add(key.split("_")[0], v["original"]["genes"])
    for g, times in zip(nci["genes"],nci["measured_log2_by_gene_time_repeat"]):
        records["NCI"][g]={t:float(np.mean(v)) for t,v in zip([60,360],times)}
    return genes, donor, records, old_delayed


def kernels(donor, genes):
    # The same native RNA half-lives and receptor trajectories are used for each laboratory.
    cache={}
    step=donor["step_minutes"]
    for dose in set(DOSES.values()):
        signal=np.clip((np.array(donor["ratios"][str(dose)])-donor["ratios"]["0.0"])/donor["donor_max_excess"],0,1)
        for delay in DELAYS:
            delayed=exponential_response(signal,delay,step) if delay else signal
            for g in genes:
                cache[dose,delay,g]=exponential_response(delayed,donor["genes"][g]["half_minutes"],step)
    return cache


def mapped(times, effects, source_response, minutes, destination_response, kinetic):
    if minutes==0:
        return 0.
    if not len(times) or minutes > 2*times[-1]:
        return np.nan
    if not kinetic:
        return float(np.interp(minutes, np.r_[0.,times],np.r_[0.,effects]))
    scale=np.divide(destination_response, source_response, out=np.zeros_like(source_response), where=source_response>1e-10)
    transported=np.log2(np.clip(1.+np.expm1(np.log(2.)*effects)*np.minimum(scale,4),.05,8.))
    return float(np.interp(minutes,times,transported))


def aggregate(donors, statistic, amplitude, dispersion):
    present=np.isfinite(donors).sum(axis=0)
    mean=np.nansum(donors,axis=0)/np.maximum(present,1)
    if statistic=="median":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            center=np.nan_to_num(np.nanmedian(donors,axis=0))
    else:
        center=mean
    # Downweight genes whose estimated cross-laboratory noise exceeds their squared mean.
    variance=np.nansum((donors-mean)**2,axis=0)/np.maximum(present-1,1)
    shrink=mean**2/(mean**2+dispersion*variance/np.maximum(present,1)+1e-30) if dispersion else 1.
    return amplitude*center*shrink


def donor_matrix(genes, records, cache, step, minutes, dose, delay, exclude=None):
    labs=[lab for lab in records if lab!=exclude]
    values=np.full((len(labs),len(genes)),np.nan)
    for li,lab in enumerate(labs):
        for gi,g in enumerate(genes):
            row=records[lab].get(g)
            if not row: continue
            times=np.array(sorted(row))
            effects=np.array([row[int(t)] for t in times])
            if delay is None:
                values[li,gi]=mapped(times,effects,None,minutes,None,False)
            else:
                source_k=cache[DOSES[lab],delay,g][np.rint(times/step).astype(int)]
                dest_k=cache[dose,delay,g][round(minutes/step)]
                values[li,gi]=mapped(times,effects,source_k,minutes,dest_k,True)
    return labs,values


def fit(genes, records, cache, step):
    # The outer evaluations use independent studies; these are the internal training folds.
    specs={"empirical_mean_scaled":[(None,"mean",a,0.) for a in AMPLITUDES],
           "empirical_median_scaled":[(None,"median",a,0.) for a in AMPLITUDES],
           "empirical_dispersion":[(None,"mean",a,d) for d in DISPERSIONS for a in AMPLITUDES],
           "kinetic_global":[(lag,"mean",a,0.) for lag in DELAYS for a in AMPLITUDES],
           PRIMARY:[(lag,"mean",a,d) for lag in DELAYS for d in DISPERSIONS for a in AMPLITUDES]}
    trials={spec:[] for options in specs.values() for spec in options}
    for lab,roster in records.items():
        clocks=sorted({t for row in roster.values() for t in row})
        losses={spec:[] for spec in trials}
        for t in clocks:
            obs=np.array([roster.get(g,{}).get(t,np.nan) for g in genes])
            matrices={lag:donor_matrix(genes,records,cache,step,t,DOSES[lab],lag,lab)[1]
                      for lag in [None,*DELAYS]}
            for spec,parts in losses.items():
                lag,stat,a,d=spec
                pred=aggregate(matrices[lag],stat,a,d)
                parts.append(float(np.nanmean(np.abs(obs-pred))))
        for spec,parts in losses.items():
            trials[spec].append(float(np.mean(parts)))
    return {m:dict(spec=list(best), internal_lab_mae=trials[best],
                   mean_internal_mae=float(np.mean(trials[best]))) for m,opts in specs.items()
            for best in [min(opts,key=lambda opt:np.mean(trials[opt]))]}


def native(donor,genes,cache,dose,minutes,delay,prediction):
    from fit_erk_rna_response import background, solve
    from simulate_mcf10a_tgfb_response import SmadDrivenCell, signal_profile, transcription_model, VALIDATED_MEDIUM
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    sbml,_=build_research_profile(background(),"flat90-pol2",RESULTS)
    k=np.array([cache[dose,delay,g][round(minutes/donor["step_minutes"])] for g in genes])
    gain=np.clip(np.expm1(np.log(2.)*prediction)/k,-.95,3.)
    runs={}
    for name,lag,roster in [("native_delayed",480,donor["genes"]),
                            ("native_multilab",delay,{g:{"gain":float(x)} for g,x in zip(genes,gain)})]:
        xml,edited=transcription_model(sbml,roster)
        cell=SmadDrivenCell(xml,{g:VALIDATED_MEDIUM.get(g,0.) for g in LIGANDS})
        idx=[cell.species.index("m_"+g) for g in genes]
        def run(d):
            cell.set_signal(signal_profile(donor,d,lag),donor["step_minutes"])
            return solve(cell,cell.initial_state.copy(),[0,minutes],1e-8).y[idx,-1]
        control,treated=run(0.),run(dose)
        if min(control.min(),treated.min())<=0: raise ValueError("Nonpositive RNA")
        runs[name]=np.log2(treated/control)
    return runs,dict(zip(genes,gain.tolist()))


def normalized_counts(counts, method):
    if method=="median":
        complete=(counts>0).all(axis=1)
        if not np.any(complete): raise ValueError("No genes positive in every sample")
        positive=counts[complete]
        factors=np.median(positive/np.exp(np.log(positive).mean(axis=1,keepdims=True)),axis=0)
    elif method=="total":
        factors=counts.sum(axis=0)
    else:
        raise ValueError("Unknown count normalization")
    if np.min(factors)<=0: raise ValueError("Empty library")
    return counts/(factors/np.exp(np.log(factors).mean()))


def forecast(minutes,doses,run_native):
    if not 0<minutes<=1440 or any(d not in set(DOSES.values()) for d in doses):
        raise ValueError("Supported time is (0, 1440] minutes and doses are 100, 200, 400 pM")
    genes,donor,records,old=sources()
    cache=kernels(donor,genes)
    step=donor["step_minutes"]; settings=fit(genes,records,cache,step)
    bundle={"genes":genes, "ids":[donor["genes"][g]["id"] for g in genes], "minutes":minutes,
            "source_labs":list(records), "settings":settings, "predictions":{}, "native_gains":{},
            "input_sha256":{n:sha(RESULTS/(n+".json.gz")) for n in FILES},
            "plan_sha256":sha(ROOT/"docs/smad_transfer_v2_plan.md"),"code_sha256":sha(__file__)}
    for dose in doses:
        matrices={lag:donor_matrix(genes,records,cache,step,minutes,dose,lag)[1] for lag in [None,*DELAYS]}
        empirical=matrices[None]
        p={"unchanged":np.zeros(len(genes)), "empirical_mean":aggregate(empirical,"mean",1.,0.),
           "empirical_median":aggregate(empirical,"median",1.,0.)}
        for lab in records:
            independent={g:np.interp(minutes,[0,*sorted(row)],[0,*[row[t] for t in sorted(row)]])
                         for g,row in records[lab].items()}
            p["direct_"+lab]=np.array([independent.get(g,0.) for g in genes])
        for label,setting in settings.items():
            lag,stat,a,d=setting["spec"];p[label]=aggregate(matrices[lag],stat,a,d)
        for label,bank in [("previous_direct",{g:r["predicted_log2"] for g,r in donor["genes"].items()}),
                           ("previous_delayed",old["variants"]["delay"]["predicted_log2"])]:
            p[label]=np.array([np.interp(minutes,donor["minutes"],bank[g][str(dose)]) for g in genes])
        if run_native:
            runs,gains=native(donor,genes,cache,dose,minutes,settings[PRIMARY]["spec"][0],p[PRIMARY])
            p.update(runs);bundle["native_gains"][str(dose)]=gains
        bundle["predictions"][str(dose)]={k:v.tolist() for k,v in p.items()}
    return bundle


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--minutes",default=960.,type=float)
    parser.add_argument("--doses",default=[100.,400.],type=float,nargs="+")
    parser.add_argument("--native",action="store_true")
    args=parser.parse_args()
    save(args.output,forecast(args.minutes,args.doses,args.native))
