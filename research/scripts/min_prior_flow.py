"""Does recent receiver tracking turnover transport to its next six-hour count?"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from math import isclose, log2
from pathlib import Path
from statistics import mean

ORIGINS = (12,18,24,30,36,42)
BASES = {"CDK2":"eligible_D", "age":"age_D", "donor_fraction":"empirical_D"}
SAVED = {"CDK2":"CDK2_coupled", "age":"age_coupled", "donor_fraction":"donor_fraction"}


def rules(n, previous_n, recent_net, donors):
    donor_rate = mean(sum(f for _, f in pair)/sum(k for k, _ in pair) for pair in donors.values())
    pairs = [v for pair in donors.values() for v in pair]
    x = [log2(k+.5) for k,_ in pairs]
    y = [f/k for k,f in pairs]
    mx, my = mean(x), mean(y)
    slope = mean((a-mx)*(b-my) for a,b in zip(x,y))/(mean((a-mx)**2 for a in x)+.25**2)
    other = n*donor_rate
    return {"other_wells":other, "previous_net":recent_net, "half":.5*(other+recent_net),
            "previous_rate":n*recent_net/previous_n, "density":n*(donor_rate+slope*(log2(n+.5)-mx))}


def aggregate(rows):
    return {"truth":sum(r["truth"] for r in rows), "flow_truth":sum(r["flow_truth"] for r in rows),
            **{k:{m:sum(r[k][m] for r in rows) for m in rows[0][k]} for k in ("flow","counts")}}


def summarize(rows):
    if not rows:
        raise ValueError("No rows to summarize")
    def scores(key, actual, log=False):
        out={}
        for method in rows[0][key]:
            errors=[r[key][method]-r[actual] for r in rows]
            values={"MAE":mean(map(abs,errors)),"mean_signed":mean(errors)}
            if log:
                values["log2_MAE"]=mean(abs(log2((r[key][method]+.5)/(r[actual]+.5))) for r in rows)
            out[method]=values
        return out
    return {"n":len(rows),"flow":scores("flow","flow_truth"),"counts":scores("counts","truth",True)}


def run(sites, frozen):
    measurements = {}
    pooled = defaultdict(list)
    for field,site in sites.items():
        well=site["well"]
        for h in ORIGINS:
            win=site["windows"][str(h)]
            previous=site["windows"][str(h-6)]
            n=win["N"]
            if n!=previous["truth"]["N_end"] or win["previous"]!=previous["N"]:
                raise ValueError("Prior interval does not exactly end at this forecast origin")
            prior_net=previous["truth"]["starts"]-previous["truth"]["ends"]
            donors=defaultdict(list)
            for source in sites.values():
                if source["well"]!=well:
                    other=source["windows"][str(h)]
                    donors[source["well"]].append((other["N"],other["truth"]["starts"]-other["truth"]["ends"]))
            if sorted(map(len,donors.values()))!=[2,2,2]:
                raise ValueError("Require two donor fields within each of three other wells")
            flow=rules(n,previous["N"],prior_net,donors)
            held=frozen[well]["predictions"][field+"|"+str(h)]
            if not isclose(flow["other_wells"],held["flow"],rel_tol=0.,abs_tol=1e-10):
                raise ValueError("The donor correction differs from the original frozen forecast")
            predicted={}
            # All biological components, including forecasts for ineligible cells, are held fixed.
            fixed={label:n+held[key]+held["residual"]-held["flow"] for label,key in BASES.items()}
            for label,original in SAVED.items():
                if not isclose(max(0.,fixed[label]+flow["other_wells"]),held["pred"][original],abs_tol=1e-10,rel_tol=0.):
                    raise ValueError("Original coupled forecast differs")
            for label,base in fixed.items():
                for m,val in flow.items():
                    predicted[label+"|"+m]=max(0.,base+val)
            for name in ("persistence","density_peers","matched_peers","recent_linear","recent_exp","WT_clock"):
                predicted["baseline|"+name]=held["pred"][name]
            # Scores and two diagnostic oracles are the only use of the future held window.
            obs=win["truth"]
            actual_flow=obs["starts"]-obs["ends"]
            if obs["N_end"]!=n+obs["splits"]+actual_flow:
                raise ValueError("Unbalanced trajectory")
            for label,base in fixed.items():
                predicted[label+"|oracle_flow"]=max(0.,base+actual_flow)
            for m,val in flow.items():
                predicted["oracle_splits|"+m]=max(0.,n+obs["splits"]+val)
            row={"truth":obs["N_end"],"flow_truth":actual_flow,"flow":flow,"counts":predicted}
            measurements[field+"|"+str(h)]=row
            pooled[well+"|"+str(h)].append(row)
    if len(measurements)!=48 or len(pooled)!=24 or any(len(g)!=2 for g in pooled.values()):
        raise ValueError("Unexpected support")
    wells={key:aggregate(rs) for key,rs in pooled.items()}
    return {"origins":ORIGINS,"primary":summarize(list(wells.values())),"field_sensitivity":summarize(list(measurements.values())),
            "by_well":{k:summarize([r for name,r in wells.items() if name.split("|")[0]==k]) for k in sorted(frozen)},
            "by_clock":{str(h):summarize([r for name,r in wells.items() if name.split("|")[1]==str(h)]) for h in ORIGINS},
            "well_windows":wells,"field_windows":measurements}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("ledger","forecast","output"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    with gzip.open(a.ledger,"rt") as led, gzip.open(a.forecast,"rt") as fit:
        out=run(json.load(led)["sites"],json.load(fit))
    out["source_sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (a.ledger,a.forecast)}
    a.output.write_text(json.dumps(out,sort_keys=True,separators=(",",":"))+"\n")
